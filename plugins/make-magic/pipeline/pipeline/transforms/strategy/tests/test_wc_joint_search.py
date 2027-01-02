"""A search compares the cards actually found, separately from the library pool."""

import pytest

from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, card, packet, ref
from pipeline.transforms.strategy.tests.test_cost_events import BASE, TAP
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_participant_contract import effect
from pipeline.transforms.strategy.tests.test_wc_payment_contract import activate
from pipeline.transforms.strategy.tests.test_wc_search_members import library
from pipeline.transforms.strategy.typed_guards import PredicateContext

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical search groups')


def landscape(**fields):
    from pipeline.transforms.strategy.joint_selection import overlap

    source = card(
        'Myriad Landscape',
        'Land',
        '{2}, {T}, Sacrifice this land: Search your library for up to two basic land cards '
        'that share a land type, put them onto the battlefield tapped, then shuffle.',
    )
    search = effect(
        event='search-library',
        result_id='lands',
        subject=ref('you'),
        library_owner=ref('you'),
        maximum=2,
        joint_condition=overlap('land_types', 'resolution'),
        found=dict(
            OBJ,
            fragment='t:basic t:land',
            zone='library',
            snapshot='resolution',
            destination='battlefield',
            token=False,
        ),
    )
    entry = effect(event='land-enters-battlefield', subject=ref('lands', 'found'), tapped=True)
    if fields.pop('explicit', False):
        entry['requires'] = [{'succeeded': 'lands'}]
    cost = dict(BASE, mana='{2}', events=[TAP, {'event': 'permanent-sacrificed', 'subject': ref('self')}])
    action = dict(
        activate(cost), effects=[search | fields, entry, effect(event='library-shuffled', subject=ref('you'))]
    )
    graph = deck((source, packet(action)))
    assert not graph.gaps
    return graph


def placement(graph, found, second, placed=None):
    (entry,) = (
        e for e in graph.abilities if e.output and e.output.event == 'land-enters-battlefield' and e.result_index == 1
    )
    uses = {(0, 'found'): tuple(found), (1, 'subject'): tuple(found if placed is None else placed)}
    forest = {'type_line': 'Basic Land — Forest'}
    ctx = PredicateContext({}, {'a': forest, 'b': forest}, {'a': forest, 'b': {'type_line': second}})
    return graph.participants(entry, {}, actor='you', uses=uses, context=ctx).possible


def test_only_the_two_actual_finds_must_share_a_land_type():
    graph = landscape()
    assert placement(graph, '', None) is True
    assert placement(graph, 'a', None) is True
    assert placement(graph, 'b', 'Basic Land') is True
    assert placement(graph, 'ab', 'Basic Snow Land — Forest', 'ba') is True
    assert placement(graph, 'ab', 'Basic Land — Island') is False
    assert placement(graph, 'ab', 'Basic Land') is False
    assert placement(graph, 'ab', 'Land — Forest') is False
    assert placement(graph, 'ab', None) is None
    assert placement(graph, 'ab', 'Basic Land — Forest Forest') is None
    assert placement(graph, 'ab', 'Basic Land — Forest Unknown') is None
    assert placement(graph, 'b', 'Land — Forest') is False
    assert placement(graph, 'ab', 'Basic Land — Forest', 'ac') is False
    assert placement(graph, 'aa', None) is False
    assert placement(graph, 'abc', None) is False
    assert placement(library(False), 'ab', 'Basic Land — Island') is True


def test_pair_needs_a_bounded_search_and_matching_snapshot():
    for fields in (
        {'maximum': 1},
        {'joint_condition': 'true'},
        {'joint_condition': '"forest" in left.objects.land_types && "forest" in right.objects.land_types'},
    ):
        with pytest.raises(ValueError):
            landscape(**fields)


@pytest.mark.parametrize('explicit', [False, True])
def test_identifying_the_found_cards_implies_success_of_that_search_only(explicit):
    from pipeline.transforms.strategy.graph_observation import Selector

    graph = landscape(explicit=explicit)
    (search,) = graph.select(Selector(0, 'search-library'))
    (entry,) = graph.select(Selector(0, 'land-enters-battlefield', 1))
    (shuffle,) = graph.select(Selector(0, 'library-shuffled'))
    assert graph.requires(entry) == (search,)
    assert graph.dependencies(entry) == (search,)
    assert graph.dependency_roles(entry) == {'subject': (search,), 'after': (search,)}
    assert entry.printed_result and bool(entry.printed_result.after) is explicit
    assert not graph.requires(shuffle)
