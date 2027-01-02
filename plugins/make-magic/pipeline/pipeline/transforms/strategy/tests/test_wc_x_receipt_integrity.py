"""A pending entry needs the card and action verified by its own search."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.action_values import ActionValues, SearchWitness, action_values
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_search_bindings import change, edge, reviewed_search


@pytest.fixture
def library(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    graph = deck(reviewed_search())
    assert not graph.gaps
    return graph


def search_for(graph, *, member='A', cast='first', choice=3, mv=3):
    search = edge(graph, 'search-library')
    use = action_values(graph, search, identity=cast, actor='you', chosen_x=choice)
    facts = {
        'actor': 'you',
        'cast_id': cast,
        'object': member,
        'object_owner': 'you',
        'origin': 'library',
        'token': False,
    }
    card = {'type_line': 'Artifact', 'cmc': mv, 'colors': ['U']}
    return Observation('search-library', facts, {}, {member: card}, announcement=use)


def entry_for(graph, pending):
    valid, found = graph.bind_pending(edge(graph, 'search-library'), pending)
    assert valid is True and found.selection is not None
    entry = edge(graph, 'artifact-enters')
    put = replace(found, event='artifact-enters', producer_key=entry.key)
    return change(put, destination='battlefield', object_controller='you')


def permitted(graph, pending):
    return graph.replace_pending(edge(graph, 'artifact-enters'), pending, ()).permitted


@pytest.mark.parametrize('swap', ['member', 'snapshot', 'cast', 'equal_x'])
def test_changed_search_witness_does_not_authorize_a_different_entry(library, swap):
    put = entry_for(library, search_for(library))
    assert permitted(library, put) is True
    receipt = put.selection
    if swap == 'member':
        changed = replace(change(put, object='B'), resolution={'B': put.resolution['A']})
        forged = replace(receipt, member='B')
    elif swap == 'snapshot':
        expensive = dict(put.resolution['A'], cmc=5)
        changed = replace(put, resolution={'A': expensive})
        forged = replace(receipt, snapshot=expensive)
    else:
        sibling = replace(put.announcement, identity='other', chosen_x=0 if swap == 'cast' else 3)
        changed = replace(change(put, cast_id='other'), announcement=sibling)
        forged = replace(receipt, identity='other', evidence=sibling)

    # A verified selection disproves a different object or cast. A
    # changed image alone cannot establish when that image was valid.
    assert permitted(library, changed) is (None if swap == 'snapshot' else False)
    assert permitted(library, replace(changed, selection=forged)) is None
    assert permitted(library, put) is True


@pytest.mark.parametrize('different', [{'mv': 5}, {'cast': 'other', 'choice': 0}])
def test_failed_search_cannot_supply_its_own_receipt(library, different):
    pending = search_for(library, **different)
    search = edge(library, 'search-library')
    valid, failed = library.bind_pending(search, pending)
    assert valid is False and failed.selection is None
    put = entry_for(library, search_for(library))
    use = pending.announcement
    assert isinstance(use, ActionValues) and pending.resolution is not None
    forged = SearchWitness(search, 'A', 'you', use.identity, use, pending.resolution['A'])
    changed = change(put, cast_id=use.identity)
    changed = replace(changed, resolution=pending.resolution, announcement=use)
    assert permitted(library, replace(changed, selection=forged)) is None
    assert permitted(library, put) is True


def test_selection_removal_and_an_independent_eligible_member(library):
    first = entry_for(library, search_for(library))
    alternate = entry_for(library, search_for(library, member='B'))
    assert permitted(library, first) is True
    assert permitted(library, replace(first, selection=None)) is None
    assert permitted(library, replace(first, selection=alternate.selection)) is False
    assert permitted(library, alternate) is True
    assert permitted(library, first) is True


def test_editing_both_copies_of_a_snapshot_cannot_rewrite_the_selection(library):
    put = entry_for(library, search_for(library))
    assert permitted(library, put) is True
    card = put.resolution['A']
    snapshot = put.selection.snapshot
    card['colors'].append('R')
    assert snapshot['colors'] == ['U']
    snapshot['colors'].append('R')
    assert permitted(library, put) is None
    card['colors'].pop()
    snapshot['colors'].pop()
    assert permitted(library, put) is True


def test_boolean_cannot_replace_the_checked_mana_value(library):
    put = entry_for(library, search_for(library, mv=1))
    assert permitted(library, put) is True
    put.resolution['A']['cmc'] = True
    assert permitted(library, put) is None
    put.resolution['A']['cmc'] = 1
    assert permitted(library, put) is True


def test_a_supplied_verdict_cannot_bypass_the_search(library):
    from pipeline.transforms.strategy.action_values import bind_selection

    search = edge(library, 'search-library')
    valid, failed = library.bind_pending(search, search_for(library, mv=5))
    assert valid is False and failed.selection is None
    _, claimed = bind_selection(library, search, failed, True)
    put = entry_for(library, search_for(library))
    attempt = replace(put, announcement=failed.announcement, resolution=failed.resolution, selection=claimed.selection)
    assert permitted(library, attempt) is None
    assert permitted(library, put) is True
