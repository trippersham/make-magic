"""Selection, entry and the landfall listener must agree on the same land."""

import json
from dataclasses import replace

import pytest

from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.card_extraction import materialize_card_edges
from pipeline.transforms.strategy.conditional_edges import _same_grant
from pipeline.transforms.strategy.engine_report import identify_engines
from pipeline.transforms.strategy.graph_observation import Selector, compile_graph, observe
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACTION,
    OBJ,
    RESULT,
    SPELL,
    graph,
    packet,
    ref,
    watcher,
)
from pipeline.transforms.strategy.tests.test_branch_coverage import GRANT
from pipeline.transforms.strategy.tests.test_conditional_edges import LAND, card

STATIC = dict(ACTION, kind='static', modifies=None)
FIELD: dict = dict(
    RESULT,
    event='type-granted',
    subject=dict(OBJ, zone='battlefield', fragment='t:land', controller='you'),
    granted_type='Desert',
)
LIBRARY: dict = dict(FIELD, subject=dict(FIELD['subject'], zone='library'))
FOREST = card('Wood', 'Land — Forest'), packet()
DESERT = watcher(LAND, fragment='t:desert')


def grant(*effects, name='Guide'):
    return card(name, 'Creature', GRANT), packet(dict(STATIC, effects=list(effects)))


def fetch(fragment='(t:basic t:land) or t:desert', *, named=True):
    """Minimize the search mode of Dance of the Tumbleweeds to a single spell."""
    source = card(
        'Fetch',
        'Sorcery',
        'Search your library for a basic land card or a Desert card and put it onto the battlefield.',
    )
    land = dict(OBJ, zone='library', fragment=fragment, token=False)
    if named:
        search = dict(
            RESULT,
            event='search-library',
            subject=ref('you'),
            library_owner=ref('you'),
            maximum=1,
            found=dict(land, destination='battlefield'),
            result_id='picked',
        )
        enter = dict(RESULT, event=LAND, subject=ref('picked', 'found'), tapped=None)
        effects = [search, enter]
    else:
        effects = [dict(RESULT, event=LAND, subject=dict(land, controller='you'), tapped=None)]
    return source, packet(dict(SPELL, moves_library=True, effects=effects))


def hits(*pairs):
    result = graph(*pairs)
    assert not result.incomplete
    return [p for p in result.paths if p.source.card == 'Fetch' and p.target.card == 'Listener']


def snapshot(tmp_path, pairs):
    """Materialize once and compare replay with the application on each edited deck."""
    answers = {c['name']: d.model_dump_json(by_alias=True) for c, d in pairs if c['oracle_text']}

    class Saved:
        def generate(self, prompt, *, schema):
            return answers.pop(json.loads(prompt.splitlines()[-1])['name'])

    def replay(items, offset):
        records = materialize_card_edges(items, backend=Saved(), model_id='fixture', store_dir=tmp_path)
        deck = compile_graph(items, records, set(load_assets().events))
        assert not deck.gaps and deck.traverse() == identify_engines({'cards': items}, store_dir=tmp_path).conditional
        answer = observe(deck, Selector(offset, LAND), Selector(offset + 2, trigger=LAND), participant=offset + 1)
        answer.verify()
        assert not answers
        return answer

    cards = [c for c, _ in pairs]
    return cards, replay


@pytest.mark.parametrize('reverse', [False, True])
def test_named_search_carries_both_scopes_through_cold_and_warm_deck_edits(tmp_path, reverse):
    pairs = [fetch(), FOREST, DESERT, grant(FIELD, LIBRARY)]
    if reverse:
        pairs.insert(0, pairs.pop())
    cards, replay = snapshot(tmp_path, pairs)
    cold = replay(cards, int(reverse))
    assert cold.status == 'supported'
    (path,) = cold.witnesses
    assert path.source.from_results and path.subject == 'Wood'
    assert path.support and path.origin_support
    assert path.support.output and path.support.output.origin == 'battlefield'
    assert path.origin_support.output and path.origin_support.output.origin == 'library'
    assert path.support.action_id == path.origin_support.action_id == (0 if reverse else 3, 1)
    assert replay([c for c in cards if c['name'] != 'Guide'], 0).status == 'incompatible'
    assert replay(cards, int(reverse)) == cold


@pytest.mark.parametrize('named', [False, True])
def test_one_zone_cannot_stand_in_for_the_other(named):
    spell = fetch(named=named)
    basic = card('Basic', 'Basic Land — Forest'), packet()
    printed = card('Dune', 'Land — Desert'), packet()
    for scopes, expected in [
        ((FIELD, LIBRARY), {'Wood', 'Basic', 'Dune'}),
        ((FIELD,), {'Basic', 'Dune'}),
        ((LIBRARY,), {'Dune'}),
        ((FIELD, LIBRARY), {'Wood', 'Basic', 'Dune'}),
    ]:
        paths = hits(spell, FOREST, basic, printed, DESERT, grant(*scopes))
        assert {p.subject for p in paths} == expected
        assert all(not p.origin_support for p in paths if p.subject != 'Wood')


@pytest.mark.parametrize('named', [False, True])
def test_library_grant_alone_can_find_the_land_without_changing_its_entry_type(named):
    listener = watcher(LAND, fragment='t:forest -t:desert')
    (path,) = hits(fetch(named=named), FOREST, listener, grant(LIBRARY))
    assert path.origin_support and not path.support
    assert not hits(fetch(named=named), FOREST, DESERT, grant(LIBRARY))


@pytest.mark.parametrize('named', [False, True])
def test_grants_cannot_cross_actions_or_sources(named):
    split = packet(dict(STATIC, effects=[FIELD]), dict(STATIC, occurrence=2, effects=[LIBRARY]))
    items = fetch(named=named), FOREST, DESERT
    assert not hits(*items, (card('Guide', 'Creature', GRANT), split))
    assert not hits(*items, grant(FIELD), grant(LIBRARY, name='Other'))


@pytest.mark.parametrize('restricted', ['library', 'battlefield'])
def test_each_grant_checks_its_recipient_before_adding_the_type(restricted):
    other = card('Plain', 'Land — Plains'), packet()
    effects = [
        dict(e, subject=dict(e['subject'], fragment='t:forest')) if e['subject']['zone'] == restricted else e
        for e in (FIELD, LIBRARY)
    ]
    (path,) = hits(fetch(), other, FOREST, DESERT, grant(*effects))
    assert path.subject == 'Wood'
    assert not hits(fetch(), other, DESERT, grant(*effects))
    assert not hits(fetch('t:desert t:plains'), FOREST, DESERT, grant(FIELD, LIBRARY))
    assert not hits(fetch(), FOREST, watcher(LAND, fragment='t:desert t:plains'), grant(FIELD, LIBRARY))


def test_unresolved_library_restriction_cannot_prove_exclusion(tmp_path):
    uncertain = dict(LIBRARY, subject=dict(LIBRARY['subject'], snapshot='resolution'))
    cards, replay = snapshot(tmp_path, [fetch(), FOREST, DESERT, grant(FIELD, uncertain)])
    answer = replay(cards, 0)
    assert answer.status == 'unknown'
    assert any(p.support and p.origin_support for p in answer.unresolved)


@pytest.mark.parametrize(
    'change',
    [
        {'action_id': (3, 2)},
        {'mode': 'other'},
        {'roll_range': (1, 5)},
        {'payment_id': (3, 2)},
        {'holder': (3, 1, 'token')},
        {'granted_by': (3, 1, 'other')},
        {'occurrence': 2},
        {'source_clause': 'Other clause'},
    ],
)
def test_matching_line_does_not_join_different_grant_routes(change):
    (path,) = hits(fetch(named=False), FOREST, DESERT, grant(FIELD, LIBRARY))
    assert path.origin_support and path.support
    assert _same_grant(path.origin_support, path.support)
    assert not _same_grant(replace(path.origin_support, **change), path.support)


def test_nonbattlefield_scope_needs_both_ownership_and_zone():
    def owned_by(owner, scope='event.origin != "battlefield"'):
        guard = {
            'slot': 'object',
            'fragment': '',
            'snapshot': 'objects',
            'condition': f'({scope}) && event.object_owner == "{owner}"',
        }
        return dict(LIBRARY, subject=dict(LIBRARY['subject'], zone=None, controller='either', guards=[guard]))

    items = fetch(), FOREST, DESERT
    (path,) = hits(*items, grant(FIELD, owned_by('you')))
    assert path.support and path.origin_support
    assert not hits(*items, grant(FIELD, owned_by('opponent')))
    assert not hits(*items, grant(FIELD, owned_by('you', 'event.origin != "battlefield" || event.cast')))
    assert not hits(*items, grant(FIELD, owned_by('you', 'event.origin != "hand"')))
    assert not hits(*items, grant(owned_by('you')))
    assert not hits(*items, grant(FIELD, dict(LIBRARY, subject=dict(LIBRARY['subject'], zone=None))))
    assert not hits(*items, grant(FIELD, dict(LIBRARY, subject=dict(LIBRARY['subject'], zone='hand'))))


@pytest.mark.parametrize('named', [False, True])
@pytest.mark.parametrize('inverse', ['library', 'battlefield'])
def test_one_continuous_grant_cannot_be_disabled_in_just_one_zone(named, inverse):
    non_desert = 't:land -t:desert'
    if inverse == 'library':
        items = fetch(non_desert, named=named), FOREST, DESERT
        required, excluded = FIELD, LIBRARY
    else:
        items = fetch(named=named), FOREST, watcher(LAND, fragment=non_desert)
        required, excluded = LIBRARY, FIELD
    assert hits(*items, grant(required))
    assert not hits(*items, grant(required, excluded))
    restricted = dict(excluded, subject=dict(excluded['subject'], fragment='t:plains'))
    assert hits(*items, grant(required, restricted))


def test_matching_alternatives_retain_only_their_own_support():
    first = grant(FIELD, LIBRARY)
    second = grant(FIELD, LIBRARY, name='Second')
    items = fetch(), FOREST, DESERT
    paths = hits(*items, first, second)
    assert len(paths) == 2
    assert {(p.support.card, p.origin_support.card) for p in paths if p.support and p.origin_support} == {
        ('Guide', 'Guide'),
        ('Second', 'Second'),
    }
    assert not hits(*items, grant(FIELD, dict(LIBRARY, granted_type='Island')))
    assert not hits(*items, grant(dict(FIELD, subject=dict(FIELD['subject'], controller='opponent')), LIBRARY))
