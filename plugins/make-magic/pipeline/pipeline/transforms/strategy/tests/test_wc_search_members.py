"""One proposed entry can reuse the verified member of a search with a larger limit."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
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
