"""One proposed entry can reuse the verified member of a search with a larger limit."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, card, packet, ref
from pipeline.transforms.strategy.tests.test_cost_events import BASE, TAP
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect
from pipeline.transforms.strategy.tests.test_wc_payment_contract import activate, sacrifice
from pipeline.transforms.strategy.tests.test_wc_payment_zones import DISCARD
from pipeline.transforms.strategy.tests.test_wc_search_bindings import change, edge

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Requires the canonical direct contract')


def library(activated):
    search = effect(
        event='search-library',
        result_id='lands',
        subject=ref('you'),
        library_owner=ref('you'),
        maximum=2,
        found=dict(
            OBJ,
            zone='library',
            fragment='t:basic t:land',
            destination='battlefield' if activated else None,
            token=False,
        ),
    )
    entry = effect(event='land-enters-battlefield', subject=ref('lands', 'found'), tapped=None if activated else True)
    effects = [search, entry, effect(event='library-shuffled', subject=ref('you'))]
    find = 'Search your library for up to two basic land cards, put them onto the battlefield'
    if activated:
        cost = dict(BASE, mana='{2}{U}', events=[TAP, DISCARD, sacrifice(fragment='t:land')])
        action = dict(activate(cost), effects=effects)
        text = '{2}{U}, {T}, Discard a card, Sacrifice a land: ' + find + ', then shuffle.'
        source = card('Dreamscape Artist', 'Creature — Human Spellshaper', text)
    else:
        action = dict(ACTION, kind='spell', participants=[], additional=None, effects=effects)
        source = card('Explosive Vegetation', 'Sorcery', find + ' tapped, then shuffle.')
    graph = deck((source, packet(action)))
    assert not graph.gaps
    return graph


@pytest.mark.parametrize('identity', ['cast_id', 'activation_id'])
def test_each_entry_requires_its_own_found_member_and_action(identity):
    graph = library(identity == 'activation_id')
    search = edge(graph, 'search-library')
    entry = edge(graph, 'land-enters-battlefield')
    pool = {i: {'name': 'Forest', 'type_line': 'Basic Land — Forest'} for i in 'abc'}
    facts = {'actor': 'you', 'token': False, 'object_owner': 'you', 'origin': 'library', identity: 'first'}

    def place(member, occurrence: str | None = 'first'):
        pending = Observation('search-library', dict(facts, object=member, **{identity: occurrence}), pool, pool)
        valid, found = graph.bind_pending(search, pending)
        assert valid is True
        return replace(found, event='land-enters-battlefield', producer_key=entry.key)

    def permitted(proposal):
        return graph.bind_pending(entry, proposal)[0]

    first, second = place('a'), place('b')
    assert permitted(first) is True
    assert permitted(second) is True
    assert permitted(change(second, object='c')) is False
    assert permitted(replace(second, selection=first.selection)) is False
    assert permitted(change(second, **{identity: 'other'})) is False
    assert permitted(change(second, **{identity: None})) is None
    unnamed = place('b', None)
    assert permitted(unnamed) is True
    assert permitted(change(unnamed, **{identity: 'first'})) is None
    assert permitted(replace(second, selection=None)) is None
    assert permitted(replace(second, resolution={'b': dict(pool['b'], owner='other')})) is None
    assert second.selection is not None
    assert permitted(replace(second, selection=replace(second.selection, member='c'))) is None
    assert permitted(second) is True
    shuffle = edge(graph, 'library-shuffled')
    player = Observation('library-shuffled', {'actor': 'you', 'object': 'you', identity: 'first'}, {})
    assert graph.bind_pending(shuffle, player)[0] is True


def test_origin_check_alone_supplies_no_found_member():
    graph = library(False)
    entry = edge(graph, 'land-enters-battlefield')
    facts = {'actor': 'you', 'object': 'a', 'origin': 'library'}
    pending = Observation('land-enters-battlefield', facts, {'a': {'type_line': 'Basic Land — Forest'}})
    valid, bound = graph.bind_pending(entry, pending)
    assert entry.output and pending.check(entry.output, holder=entry.object_id, producer=True) is True
    assert valid is None and bound.selection is None
    assert graph.bind_pending(entry, change(pending, origin='hand'))[0] is False
    assert graph.bind_pending(entry, change(pending, cast_id='one'))[0] is None
    assert graph.bind_pending(entry, replace(pending, producer_key=entry.key))[0] is None
    assert graph.bind_pending(entry, bound)[0] is None


@pytest.mark.parametrize('activated', [False, True])
@pytest.mark.parametrize('field', ['amount', 'quantity'])
def test_named_find_checks_the_count_before_issuing_a_receipt(activated, field):
    graph = library(activated)
    search = edge(graph, 'search-library')
    pool = {i: {'name': 'Forest', 'type_line': 'Basic Land — Forest'} for i in 'abc'}
    facts = {'actor': 'you', 'object': 'a', 'token': False, 'object_owner': 'you', 'origin': 'library'}
    pending = Observation('search-library', facts, pool, pool)
    for count, expected in ((2, True), (3, False), (0, False), (None, None), (1, True)):
        valid, bound = graph.bind_pending(search, change(pending, **{field: count}))
        assert valid is expected
        assert (bound.selection is not None) is (valid is True)
    # An individual receipt without a group count can still identify one member.
    assert graph.bind_pending(search, pending)[0] is True
    assert graph.bind_pending(search, change(pending, amount=1, quantity=2))[0] is False


@pytest.mark.parametrize('activated', [False, True])
def test_direct_entry_preserves_the_found_role_on_one_action(activated):
    graph = library(activated)
    search = edge(graph, 'search-library')
    entry = edge(graph, 'land-enters-battlefield')

    def placement(found, placed):
        assert entry.result_index is not None and search.result_index is not None
        uses = {(entry.result_index, 'subject'): tuple(placed)}
        if found is not None:
            uses[search.result_index, 'found'] = tuple(found)
        return graph.participants(entry, {}, actor='you', uses=uses).possible

    assert placement(None, 'a') is None
    assert placement('', 'a') is False
    assert placement('', '') is True
    assert placement(None, '') is None
    assert placement('a', 'a') is True
    assert placement('ab', 'ba') is True
    assert placement('ab', 'a') is False
    assert placement('ab', 'ac') is False
    assert placement('ab', 'abc') is False
    assert placement('abc', 'abc') is False
    assert placement('aa', 'aa') is False
    assert placement('ab', 'aa') is False
    assert placement(('a', None), 'ab') is None
    assert placement('ab', 'ab') is True

    # Role compatibility cannot supply a receipt for an individual move.
    assert entry.output
    pending = Observation(entry.output.event, {'object': 'a', 'actor': 'you', 'origin': 'library'}, {})
    assert graph.bind_pending(entry, pending)[0] is None


def test_entry_reuses_the_cast_identified_by_the_search_payment():
    graph = library(False)
    search = edge(graph, 'search-library')
    entry = edge(graph, 'land-enters-battlefield')
    pool = {'a': {'type_line': 'Basic Land — Forest'}}
    facts = {'actor': 'you', 'object': 'a', 'token': False, 'object_owner': 'you', 'origin': 'library'}
    total = CastPaymentTotal('first', '0', 'you', 4)
    pending = Observation('search-library', facts, pool, pool, cast_payment=total)
    valid, found = graph.bind_pending(search, pending)
    assert valid and found.selection
    move = replace(found, event='land-enters-battlefield', producer_key=entry.key)
    assert graph.bind_pending(entry, move)[0] is True
    assert graph.bind_pending(entry, replace(move, cast_payment=replace(total, cast_id='other')))[0] is False
    assert graph.bind_pending(entry, replace(move, cast_payment=None))[0] is None
    assert graph.bind_pending(entry, change(replace(move, cast_payment=None), cast_id='first'))[0] is True
