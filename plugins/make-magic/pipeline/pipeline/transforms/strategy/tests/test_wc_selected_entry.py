"""A battlefield entry keeps the selected card and its own entry rules."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, OBJ, card, packet, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_participant_contract import STATIC, effect, spell
from pipeline.transforms.strategy.tests.test_wc_search_bindings import change, edge
from pipeline.transforms.strategy.tests.test_wc_search_members import library

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical entry evidence')
LAND = 'land-enters-battlefield'


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def test_hand_assignment_supplies_the_entrants_own_tapped_rule():
    slot = named(eligible=dict(OBJ, zone='hand', fragment='t:land', token=False, controller='either'))
    put = effect(
        event=LAND,
        subject=ref('chosen'),
        tapped=None,
        optional=True,
        conditions=['You may put a land card from your hand onto the battlefield.'],
    )
    source = card(
        'Growth Spiral', 'Instant', 'Draw a card. You may put a land card from your hand onto the battlefield.'
    )
    own = effect(event=LAND, subject=ref('self'), tapped=True, optional=False)
    graph = deck(
        (source, packet(dict(spell([slot], put), effects=[effect(DRAW), put]))),
        (card('Forest', 'Basic Land — Forest'), packet()),
        (card('Seaside Citadel', 'Land', 'This land enters tapped.'), packet(dict(STATIC, effects=[own]))),
    )
    assert not graph.gaps
    entry = edge(graph, LAND)
    for pos, tapped in [(1, False), (2, True), (1, False)]:
        member = Member('land', 'object', pos, owner='you', zone='hand', token=False)
        proof = ParticipantEvidence(entry, {'chosen': (member,)}, {}, 'you')
        cards = {'land': graph.cards[pos]}
        facts = {'actor': 'you', 'object': 'land', 'origin': 'hand', 'token': False, 'object_owner': 'you'}
        pending = Observation(LAND, facts, cards, resolution=cards, participants=proof)
        for extra in ({}, {'tapped': tapped}):
            outcome = graph.replace_pending(entry, change(pending, **extra), ())
            assert outcome.observed and outcome.observed.completed
            assert outcome.observed.facts['tapped'] is tapped
        assert graph.replace_pending(entry, change(pending, tapped=not tapped), ()).permitted is False


def test_removing_search_evidence_never_completes_an_entry():
    graph = library(False)
    entry = edge(graph, LAND)
    search = edge(graph, 'search-library')
    objects = {'a': card('Forest', 'Basic Land — Forest'), 'b': card('Magosi, the Waterveil', 'Land')}
    facts = {'actor': 'you', 'object': 'a', 'origin': 'library', 'token': False, 'object_owner': 'you'}
    valid, found = graph.bind_pending(search, Observation('search-library', facts, objects))
    assert valid and found.selection
    pending = Observation(LAND, facts, objects)
    verified = replace(pending, selection=found.selection)
    assert graph.replace_pending(entry, verified, ()).observed
    assert graph.replace_pending(entry, change(verified, object='b'), ()).permitted is False
    for member in ('a', 'b'):
        for key in (entry.key, None):
            proposal = replace(change(pending, object=member), producer_key=key)
            outcome = graph.replace_pending(entry, proposal, ())
            assert outcome.permitted is None and outcome.observed is None
    assert graph.replace_pending(entry, verified, ()).observed


def test_named_search_keeps_the_found_forests_entry_rule():
    source = card(
        'Skyshroud Claim',
        'Sorcery',
        'Search your library for up to two Forest cards, put them onto the battlefield, then shuffle.',
    )
    search = effect(
        event='search-library',
        subject=ref('you'),
        library_owner=ref('you'),
        maximum=2,
        found=dict(OBJ, zone='library', fragment='t:forest', token=False),
        result_id='lands',
    )
    put = effect(event=LAND, subject=ref('lands', 'found'), tapped=None)
    action = dict(spell([], search), effects=[search, put, effect(event='library-shuffled', subject=ref('you'))])
    own = effect(event=LAND, subject=ref('self'), tapped=True, optional=False)
    triome = card('Ketria Triome', 'Land — Forest Island Mountain', 'This land enters tapped.')
    graph = deck((source, packet(action)), (triome, packet(dict(STATIC, effects=[own]))))
    assert not graph.gaps
    entry = edge(graph, LAND)
    facts = {'actor': 'you', 'object': 'a', 'origin': 'library', 'token': False, 'object_owner': 'you'}
    pending = Observation('search-library', facts, {'a': graph.cards[1]})
    valid, found = graph.bind_pending(edge(graph, 'search-library'), pending)
    assert valid and found.selection
    put_land = replace(pending, event=LAND, selection=found.selection)
    outcome = graph.replace_pending(entry, put_land, ())
    assert outcome.observed and outcome.observed.facts['tapped'] is True
    assert graph.replace_pending(entry, change(put_land, tapped=False), ()).permitted is False
    swapped = replace(put_land, objects={'a': card('Mountain', 'Basic Land — Mountain')})
    assert graph.replace_pending(entry, swapped, ()).observed is None
