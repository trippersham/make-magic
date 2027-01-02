"""An entry sacrifice creates a new action. Only the found land depends on the find."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.direct_graph import compile_card
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector, observe
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    OBJ,
    RESULT,
    TRIGGER,
    archived_packet,
    card,
    packet,
    ref,
    trigger,
    watcher,
)
from pipeline.transforms.strategy.tests.test_cost_events import BASE
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

ENTER = 'land-enters-battlefield'
SAC = 'permanent-sacrificed'
SEARCH = 'search-library'
SELF = 'permanent-enters-battlefield'
CYCLE = [
    ('Cabaretti Courtyard', ('Mountain', 'Forest', 'Plains'), True),
    ('Maestros Theater', ('Island', 'Swamp', 'Mountain'), True),
    ('Riveteers Overlook', ('Swamp', 'Mountain', 'Forest'), False),
    ('Brokers Hideout', ('Forest', 'Plains', 'Island'), False),
    ('Obscura Storefront', ('Plains', 'Island', 'Swamp'), True),
]
BASICS = ['Plains', 'Island', 'Swamp', 'Mountain', 'Forest']


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def fetch(name, kinds, success, *, event=SELF, snapshot='resolution'):
    clause = (
        f'When you do, search your library for a basic {kinds[0]}, {kinds[1]}, or {kinds[2]} card, '
        'put it onto the battlefield tapped, then shuffle and you gain 1 life.'
    )
    source = card(name, 'Land', f'When this land enters, sacrifice it. {clause}')
    sacrifice = dict(RESULT, event=SAC, subject=ref('self'), result_id='sacrificed', optional=False)
    first = dict(TRIGGER, id='entry', triggers=[trigger(event, subject='self')], effects=[sacrifice])
    fragment = 't:basic (' + ' or '.join('t:' + k.lower() for k in kinds) + ')'
    found = dict(OBJ, zone='library', destination='battlefield', fragment=fragment, token=False, snapshot=snapshot)
    search = dict(
        RESULT, event=SEARCH, result_id='searched', subject=ref('you'), library_owner=ref('you'), maximum=1, found=found
    )
    move = dict(
        RESULT, event=ENTER, tapped=True, subject=ref('searched', 'found'), after=[ref('searched')] if success else []
    )
    shuffle = dict(RESULT, event='library-shuffled', subject=ref('you'))
    gain = dict(RESULT, event='lifegain', subject=ref('you'), quantity=1)
    second = dict(
        TRIGGER,
        occurrence=2,
        source_clause=clause,
        created_by=ref('entry', 'action'),
        triggers=[dict(trigger(SAC, subject='self'), same_as=ref('sacrificed'))],
        moves_library=True,
        effects=[dict(result, optional=False) for result in (search, move, shuffle, gain)],
    )
    return source, archived_packet(first, second)


def orb():
    source = card('Zuran Orb', 'Artifact', 'Sacrifice a land: You gain 2 life.')
    land = dict(OBJ, fragment='t:land', zone='battlefield', controller='you')
    pay = {'event': SAC, 'subject': land, 'quantity': 1}
    gain = dict(RESULT, event='lifegain', subject=ref('you'), quantity=2, optional=False)
    return source, archived_packet(dict(ACT, cost=dict(BASE, events=[pay]), effects=[gain]))


@pytest.mark.parametrize('name,kinds,success', CYCLE)
def test_only_the_entry_sacrifice_triggers_the_search(name, kinds, success):
    graph = deck(fetch(name, kinds, success), orb(), watcher(SAC))
    assert not graph.gaps
    sacrifice, search, put, shuffle, gain = graph.select(Selector(0))
    assert [a.output.event for a in graph.select(Selector(0)) if a.output] == [
        SAC,
        SEARCH,
        ENTER,
        'library-shuffled',
        'lifegain',
    ]
    assert sacrifice.action_id != search.action_id == put.action_id
    assert not sacrifice.payment_id and not sacrifice.cost and not put.payment_id
    assert put.tapped and gain.quantity == 1
    assert observe(graph, Selector(0, ENTER, line=0), Selector(0, SAC), participant=0).status == 'supported'
    for effect in (search, shuffle, gain):
        assert effect.action_id == search.action_id and not effect.payment_id
        assert graph.dependency_roles(effect) == {'trigger': (sacrifice,)}
        assert effect.output
        listener = Selector(0, effect.output.event)
        assert observe(graph, Selector(0, SAC), listener, participant=0).status == 'supported'
        assert observe(graph, Selector(1, SAC), listener, participant=0).status == 'incompatible'
    assert graph.dependency_roles(put) == {
        'trigger': (sacrifice,),
        'subject': (search,),
        **({'after': (search,)} if CANONICAL or success else {}),
    }
    paid, benefit = graph.select(Selector(1))
    assert paid.payment_id and paid.payment_id == benefit.payment_id
    for position in (0, 1):
        assert observe(graph, Selector(position, SAC), Selector(2, 'draw-a-card'), participant=0).status == 'supported'


@pytest.mark.parametrize(
    'explicit', [True, pytest.param(False, marks=pytest.mark.skipif(not CANONICAL, reason='Implicit find'))]
)
@pytest.mark.parametrize('snapshot,expected', [('objects', 'supported'), ('resolution', 'unknown')])
def test_reflexive_search_is_checked_before_its_dependent_entry(explicit, snapshot, expected):
    """The dependent entry must see the search on the same reflexive action."""
    land = fetch(*CYCLE[0][:2], success=explicit, event=ENTER, snapshot=snapshot)
    graph = deck(land, watcher(ENTER), (card('Plains', 'Basic Land — Plains'), packet()), orb())
    assert not graph.gaps
    move = Selector(0, ENTER, line=1)
    assert observe(graph, Selector(0, SAC), move, participant=0).status == expected
    assert observe(graph, Selector(3, SAC), move, participant=0).status == 'incompatible'
    assert observe(graph, move, Selector(1, 'draw-a-card'), participant=2).status == expected
    if snapshot == 'objects':
        miss = deck(land, watcher(ENTER), (card('Island', 'Basic Land — Island'), packet()))
        assert observe(miss, move, Selector(1, 'draw-a-card'), participant=2).status == 'incompatible'
        for event in ('library-shuffled', 'lifegain'):
            assert observe(miss, Selector(0, SAC), Selector(0, event), participant=0).status == 'supported'


@pytest.mark.skipif(not CANONICAL, reason='Canonical search receipts')
@pytest.mark.parametrize('name,kinds,success', CYCLE)
def test_search_binds_the_qualified_basic_at_resolution(name, kinds, success):
    graph = deck(fetch(name, kinds, success))
    assert not graph.gaps
    _, search, put, _, _ = graph.abilities
    facts = {'actor': 'you', 'object_owner': 'you', 'origin': 'library', 'token': False, 'object': 'a'}
    forest = {'type_line': 'Basic Land — Forest'}
    pending = Observation(SEARCH, facts, {'a': forest})
    assert graph.bind_pending(search, pending)[0] is None
    for kind in BASICS:
        basic = {'type_line': 'Basic Land — ' + kind}
        proposal = replace(pending, resolution={'a': basic, 'b': basic})
        valid, found = graph.bind_pending(search, proposal)
        assert valid is (kind in kinds)
        if valid:
            entry = replace(found, event=ENTER, producer_key=put.key)
            assert graph.bind_pending(put, entry)[0] is True
            assert graph.bind_pending(put, replace(entry, selection=None))[0] is None
            assert graph.bind_pending(put, replace(entry, facts=dict(facts, object='b')))[0] is False
    dual = {'type_line': 'Land — Mountain Forest', 'name': 'Cinder Glade'}
    assert graph.bind_pending(search, replace(pending, resolution={'a': dual}))[0] is False


@pytest.mark.parametrize('types', ['Artifact', 'Artifact Land', ''])
def test_a_generic_entry_needs_one_matching_printed_type(types):
    source, doc = fetch(*CYCLE[0])
    report = compile_card(doc, [source['oracle_text']], dict(source, type_line=types), 0)
    assert 'printed-payment-scope' in {d.code for d in report.diagnostics}
    assert not report.abilities


@pytest.mark.parametrize('broken', ['subject', 'actor', 'same_as', 'creator', 'clause', 'found'])
def test_unrelated_or_incomplete_references_cannot_release_the_dependent_result(broken):
    source, doc = fetch(*CYCLE[0])
    first, second = doc.model_dump(by_alias=True, mode='json')['abilities']
    if broken == 'subject':
        first['triggers'][0]['match']['subject'] = 'any'
    elif broken == 'actor':
        first['triggers'][0]['match']['actor'] = 'either'
    elif broken == 'same_as':
        second['triggers'][0]['same_as'] = None
    elif broken == 'creator':
        second['created_by'] = ref('unrelated', 'action')
    elif broken == 'clause':
        second['source_clause'] = 'When you do, search your library'
    else:
        second['effects'][1]['subject'] = ref('sacrificed', 'found')
    graph = deck((source, packet(first, second)))
    assert graph.gaps and not graph.select(Selector(0, ENTER))
    if broken != 'found':
        assert not graph.select(Selector(0, SEARCH))


@pytest.mark.parametrize(
    'name,types,line',
    [
        (
            'Claim the Kingdom',
            'Enchantment — Plan',
            'When the fourth plan counter is put on this enchantment, sacrifice it. '
            'When you do, put an indestructible counter on target creature you control.',
        ),
        (
            'The Falcon, Airship Restored',
            'Legendary Artifact — Vehicle',
            'Whenever The Falcon deals combat damage to a player, you may sacrifice it. '
            'When you do, return target creature card from your graveyard to the battlefield.',
        ),
    ],
)
def test_a_similar_sacrifice_clause_does_not_corroborate_a_self_entry(name, types, line):
    _, doc = fetch(*CYCLE[0])
    report = compile_card(packet(doc.abilities[0]), [line], card(name, types, line), 0)
    assert 'printed-payment-scope' in {d.code for d in report.diagnostics}
    assert not report.abilities
