"""A library card with unrestricted control still belongs to the searcher's library."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, card, packet, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_participant_contract import effect, spell
from pipeline.transforms.strategy.tests.test_wc_search_bindings import change, edge

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Requires the canonical direct contract')
SEARCH = 'search-library'
ENTER = 'land-enters-battlefield'
SHUFFLE = 'library-shuffled'
RESHAPE = ('Reshape the Earth', 'up to ten land cards', 't:land', 10)
PATH = ("Ranger's Path", 'up to two Forest cards', 't:forest', 2)


def library(case=RESHAPE, *, controller='either', zone='library', **changes):
    name, count, fragment, maximum = case
    text = f'Search your library for {count}, put them onto the battlefield tapped, then shuffle.'
    found = dict(
        OBJ,
        zone=zone,
        fragment=fragment,
        token=False,
        controller=controller,
        snapshot='resolution',
        destination='battlefield',
    )
    find = (
        effect(
            event=SEARCH,
            subject=ref('you'),
            library_owner=ref('you'),
            found=found,
            maximum=maximum,
            result_id='searched',
            conditions=[count],
            optional=False,
        )
        | changes
    )
    put = effect(
        event=ENTER,
        subject=ref('searched', 'found'),
        requires=[{'succeeded': 'searched'}],
        tapped=True,
        optional=False,
    )
    shuffle = effect(event=SHUFFLE, subject=ref('you'), optional=False)
    action = dict(spell([], find), effects=[find, put, shuffle])
    return deck((card(name, 'Sorcery', text), packet(action)))


@pytest.mark.parametrize('case', [RESHAPE, PATH])
def test_search_group_keeps_the_bound_and_all_found_members(case):
    graph = library(case)
    assert not graph.gaps
    search, entry, shuffle = (edge(graph, event) for event in (SEARCH, ENTER, SHUFFLE))
    assert search.output and entry.output and shuffle.output
    assert search.output.actor == entry.output.actor == shuffle.output.actor == 'you'
    assert search.output.origin == entry.output.origin == 'library'
    assert search.output.destination is None and entry.tapped is True
    assert graph.requires(entry) == (search,)
    assert graph.dependency_roles(entry)['subject'] == (search,)
    assert not graph.dependencies(shuffle)
    empty = Observation(SHUFFLE, {'actor': 'you', 'object': 'you'}, {})
    assert graph.bind_pending(shuffle, empty)[0] is True
    assert not graph.select(Selector(0, 'card-played'))

    def place(found, put):
        assert entry.result_index is not None and search.result_index is not None
        uses = {(entry.result_index, 'subject'): put}
        if found is not None:
            uses[search.result_index, 'found'] = found
        return graph.participants(entry, {}, actor='you', uses=uses).possible

    group = tuple(str(i) for i in range(case[3]))
    assert place((), ()) is True
    assert place(None, ()) is None
    assert place(group, group[:-1]) is False
    assert place(('a', 'a'), ('a', 'a')) is False
    excess = (*group, 'extra')
    assert place(excess, excess) is False
    assert place(group, group[::-1]) is True


@pytest.mark.parametrize('case', [RESHAPE, PATH])
def test_found_card_keeps_its_library_and_supplies_only_its_own_tapped_entry(case):
    graph = library(case)
    assert not graph.gaps
    search, entry = edge(graph, SEARCH), edge(graph, ENTER)
    pool = {
        'a': card('Forest', 'Basic Land — Forest'),
        'b': card('Command Tower', 'Land'),
        'c': card('Sol Ring', 'Artifact'),
    }
    facts = {
        'actor': 'you',
        'cast_id': 'cast',
        'object': 'a',
        'origin': 'library',
        'object_owner': 'you',
        'token': False,
    }
    pending = Observation(SEARCH, facts, pool, pool)
    for proposal, expected in (
        (change(pending, object='b'), case == RESHAPE),
        (change(pending, object='c'), False),
        (change(pending, token=True), False),
        (change(pending, actor='opponent'), False),
        (change(pending, actor=None), None),
        (change(pending, object_owner='opponent'), False),
        (change(pending, object_owner=None), None),
        (replace(pending, resolution=None), None),
        (change(pending, amount=0), False),
        (change(pending, amount=case[3] + 1), False),
        (change(pending, amount=case[3]), True),
    ):
        valid, bound = graph.bind_pending(search, proposal)
        assert valid is expected
        assert (bound.selection is not None) is (valid is True)

    valid, found = graph.bind_pending(search, pending)
    assert valid and found.selection
    move = replace(found, event=ENTER, producer_key=entry.key)
    for proposal, expected in (
        (replace(move, selection=None), None),
        (change(move, object='b'), False),
        (change(move, cast_id='another'), False),
        (change(move, object_controller='opponent'), False),
        (change(move, destination='hand'), False),
        (change(move, played=True), False),
        (change(move, tapped=False), False),
        (move, True),
    ):
        assert graph.replace_pending(entry, proposal, ()).permitted is expected
    result = graph.replace_pending(entry, move, ())
    assert result.observed and result.observed.facts['tapped'] is True


@pytest.mark.parametrize(
    'changes',
    [
        {'controller': 'opponent'},
        {'zone': 'hand'},
        {'library_owner': None},
        {'library_owner': {'kind': 'player', 'player': 'opponent', 'guards': []}},
        {'subject': {'kind': 'player', 'player': 'either', 'guards': []}, 'library_owner': None},
    ],
)
def test_unresolved_or_conflicting_search_keeps_only_the_independent_shuffle(changes):
    graph = library(**changes)
    assert graph.gaps
    assert not graph.select(Selector(0, SEARCH))
    assert not graph.select(Selector(0, ENTER))
    assert edge(graph, SHUFFLE).output


@pytest.mark.parametrize('controller', ['either', None])
@pytest.mark.parametrize('phase', ['search', 'entry'])
def test_search_permission_cannot_stand_in_for_ownership_of_a_named_find(controller, phase):
    graph = library(controller=controller)
    search, entry = edge(graph, SEARCH), edge(graph, ENTER)
    pool = {'a': card('Forest', 'Basic Land — Forest')}
    facts = {'actor': 'you', 'object': 'a', 'origin': 'library', 'token': False, 'source_controller': 'Alice'}
    pending = Observation(SEARCH, facts, pool, pool)
    if phase == 'search':
        valid, bound = graph.bind_pending(search, pending)
        # A player can search even when no find can be proven. The
        # search itself must not produce a usable member or an entry.
        assert valid is True and bound.selection is None
        assert graph.replace_pending(search, pending, ()).permitted is True
        assert graph.bind_pending(entry, replace(bound, event=ENTER, producer_key=entry.key))[0] is None
        missing = change(pending, object_owner=None)
        assert graph.bind_pending(search, missing)[0] is None
        return
    valid, found = graph.bind_pending(search, change(pending, object_owner='Alice'))
    assert valid and found.selection
    move = replace(found, event=ENTER, producer_key=entry.key)
    assert graph.bind_pending(entry, change(move, object_owner='opponent'))[0] is False
    assert graph.bind_pending(entry, change(move, object_owner='Bob', source_controller='Bob'))[0] is False
    assert graph.bind_pending(entry, change(move, object_owner=None, played=True))[0] is False
    assert graph.bind_pending(entry, change(move, object_owner=None))[0] is None
    assert graph.bind_pending(entry, move)[0] is True


@pytest.mark.parametrize(
    ('name', 'description', 'fragment', 'typ', 'reveal'),
    [
        ('Demonic Tutor', 'a card', '', 'Creature', False),
        ('Fabricate', 'an artifact card', 't:artifact', 'Artifact', True),
        ('Sylvan Scrying', 'a land card', 't:land', 'Land', True),
    ],
)
def test_named_find_controls_the_reveal_and_move_to_hand(name, description, fragment, typ, reveal):
    text = f'Search your library for {description}, '
    if reveal:
        text += 'reveal it, '
    text += 'put it into your hand, then shuffle.'
    found = dict(
        OBJ, zone='library', fragment=fragment, token=False, controller=None, snapshot='resolution', destination='hand'
    )
    find = effect(
        event=SEARCH,
        subject=ref('you'),
        library_owner=ref('you'),
        found=found,
        maximum=1,
        result_id='searched',
        optional=False,
    )
    member = {'subject': ref('searched', 'found'), 'requires': [{'succeeded': 'searched'}], 'optional': False}
    results = [effect(event='card-put-into-hand', **member)]
    if reveal:
        results.insert(0, effect(event='card-revealed', from_top=None, **member))
    shuffle = effect(event=SHUFFLE, subject=ref('you'), optional=False)
    action = dict(spell([], find), effects=[find, *results, shuffle])
    g = deck((card(name, 'Sorcery', text), packet(action)))
    assert not g.gaps
    s = edge(g, SEARCH)
    assert not g.dependencies(edge(g, SHUFFLE))
    pool = {k: card(k, typ) for k in ('a', 'b')}
    facts = {
        'actor': 'you',
        'cast_id': 'first',
        'object': 'a',
        'origin': 'library',
        'object_owner': 'you',
        'token': False,
        'amount': 1,
    }
    pending = Observation(SEARCH, facts, pool, pool)
    assert g.bind_pending(s, change(pending, object_owner='opponent'))[0] is False
    ok, receipt = g.bind_pending(s, pending)
    assert ok and receipt.selection
    for declaration in results:
        event = declaration['event']
        result = edge(g, event)
        assert result.result_index is not None
        assert g.requires(result) == (s,)
        use = replace(receipt, event=event, producer_key=result.key)
        assert g.bind_pending(result, use)[0] is True
        for changed in ({'object': 'b'}, {'cast_id': 'other'}, {'object_owner': 'opponent'}):
            assert g.bind_pending(result, change(use, **changed))[0] is False
        assert g.bind_pending(result, replace(use, selection=None))[0] is None
        for members, want in [(('a',), True), (('b',), False), (('a', 'b'), False), (('a',), True)]:
            uses = {(0, 'found'): ('a',), (result.result_index, 'subject'): members}
            assert g.participants(result, {}, actor='you', uses=uses).possible is want
