"""Cleave keeps the found participant and the successful search on the same route."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.cleave_rules import Cleave
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_cleave import LAND, OTHER, check, proposal, study


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def linked(*explicit: int, name='seek', keep=''):
    source, doc = study(name=name)
    wire = doc.model_dump(by_alias=True)
    effects = wire['abilities'][0]['effects']
    for index in explicit:
        effects[index]['after'] = [ref(name, 'action')]
    for effect in effects:
        if effect['event'] == keep:
            (span,) = effect['conditions']
            source['oracle_text'] = source['oracle_text'].replace(span, span[1:-1])
            effect['conditions'].clear()
    return source, Extraction.model_validate(wire)


@pytest.mark.parametrize('explicit', [(), (1,), (2,), (1, 2)])
def test_success_and_found_identity_have_one_supplier_and_keep_their_evidence(explicit):
    graph = deck(linked(*explicit, name='chosen'))
    assert not graph.gaps
    (rule,) = graph.discover_regulations(proposal())
    assert isinstance(rule, Cleave)
    for index, use in enumerate((rule.reveal, rule.move), 1):
        assert use.declaration is rule.search.declaration
        assert use.printed_result is not None
        assert [a.origin for a in use.printed_result.after] == (['chosen'] if index in explicit else [])
        assert graph.dependency_roles(use) == {'subject': (rule.search,), 'after': (rule.search,)}
        assert graph.requires(use) == graph.dependencies(use) == (rule.search,)
    (shuffle,) = graph.select(Selector(0, 'library-shuffled'))
    assert graph.requires(shuffle) == graph.requires(rule.search) == ()
    assert check(graph, rule, LAND) is True
    assert check(graph, rule, OTHER) is False
    assert check(graph, rule, OTHER, elected=True) is True
    assert check(graph, rule, LAND, moved=('wrong',)) is False
    assert check(graph, rule, None) is True
    assert check(graph, rule, None, elected=True) is None


@pytest.mark.parametrize('keep', ['search-library', 'card-revealed'])
def test_explicit_success_does_not_expand_the_election(keep):
    graph = deck(linked(1, 2, keep=keep))
    assert not graph.gaps
    (rule,) = graph.discover_regulations(proposal())
    assert isinstance(rule, Cleave)
    quality = keep == 'search-library'
    assert rule.edge.bracketed == ((rule.reveal if quality else rule.search).key,)
    assert check(graph, rule, OTHER, elected=True, revealed=('C',)) is (not quality)
    assert check(graph, rule, OTHER, elected=True) is False
    assert check(graph, rule, LAND, elected=True, revealed=() if quality else ('L',)) is True


@pytest.mark.parametrize(
    'change',
    [
        {'after': ()},
        {'after': ('absent',)},
        {'from_results': ()},
        {'action_id': (0, 22)},
        {'payment_id': (0, 22)},
        {'occurrence': 2},
        {'mode': 'other'},
        {'route_index': 2},
        {'output': None},
    ],
)
def test_current_binding_cannot_borrow_another_route_or_lose_a_requirement(change):
    graph = deck(linked(), linked())
    (rule,) = graph.discover_regulations(proposal())
    assert isinstance(rule, Cleave)
    for use in (rule.reveal, rule.move):
        changed = replace(graph, abilities=tuple(replace(e, **change) if e is use else e for e in graph.abilities))
        assert not changed.discover_regulations(proposal())
        assert changed.discover_regulations(proposal('1'))
    assert check(graph, rule, LAND) is True


def test_current_search_needs_the_original_actor_window_and_supplier():
    graph = deck(linked(1, 2), linked(1, 2))
    (rule,) = graph.discover_regulations(proposal())
    assert isinstance(rule, Cleave)
    search = rule.search
    assert search.output
    for fields in ({'actor': 'opponent'}, {'snapshot': 'objects'}, {'guards': []}):
        other = replace(search, output=search.output.model_copy(update=fields))
        changed = replace(graph, abilities=tuple(other if e is search else e for e in graph.abilities))
        assert not changed.discover_regulations(proposal())
        assert changed.discover_regulations(proposal('1'))
    missing = replace(graph, abilities=tuple(e for e in graph.abilities if e is not rule.search))
    assert missing.requires(rule.move) == (None,)
    assert not missing.discover_regulations(proposal())
    assert check(missing, rule, LAND) is None
    assert check(graph, rule, LAND) is True


def test_success_of_the_reveal_cannot_stand_in_for_the_search():
    source, doc = linked(1)
    wire = doc.model_dump(by_alias=True)
    _, reveal, move, _ = wire['abilities'][0]['effects']
    reveal['result_id'] = 'shown'
    move['after'] = [ref('shown', 'action')]
    graph = deck((source, Extraction.model_validate(wire)))
    (found,) = graph.select(Selector(0, 'search-library'))
    (shown,) = graph.select(Selector(0, 'card-revealed'))
    (moved,) = graph.select(Selector(0, 'card-put-into-hand'))
    assert graph.dependency_roles(moved) == {'subject': (found,), 'after': (shown,)}
    assert graph.gaps and not graph.discover_regulations(proposal())
    assert deck(linked(1, 2)).discover_regulations(proposal())


@pytest.mark.parametrize('owner_guard', [True, False])
def test_searcher_and_library_owner_each_need_evidence(owner_guard):
    from pipeline.transforms.strategy.event_evidence import Observation

    source, doc = linked(1, 2)
    wire = doc.model_dump(by_alias=True)
    if not owner_guard:
        wire['abilities'][0]['effects'][0]['found']['guards'].clear()
    graph = deck((source, Extraction.model_validate(wire)))
    (rule,) = graph.discover_regulations(proposal())
    assert isinstance(rule, Cleave)
    assert rule.search.declaration and rule.search.declaration.model_dump(by_alias=True) == wire['abilities'][0]
    (player,) = (port for e, port in graph.supplies if e is rule.search and port.subject == 'player')
    no_find = Observation('search-library', {'actor': 'you', 'object': 'you', 'origin': 'library'}, {})
    assert no_find.check(player, holder=rule.search.object_id, producer=True) is True
    assert LAND.resolution is not None
    for actor, owner, expected in (
        ('you', 'you', True),
        ('opponent', 'you', False),
        ('you', 'opponent', False),
        (None, 'you', None),
        ('you', None, None),
        ('you', 'you', True),
    ):
        facts = {'actor': actor, 'object': 'L', 'origin': 'library', 'object_owner': owner, 'token': False}
        pending = Observation('search-library', facts, {}, resolution={'L': LAND.resolution})
        assert graph.bind_pending(rule.search, pending)[0] is expected


def test_only_the_qualified_brackets_can_supply_implied_success():
    from pipeline.transforms.strategy.cleave_rules import bind_success

    graph = deck(linked())
    (rule,) = graph.discover_regulations(proposal())
    assert isinstance(rule, Cleave)
    bare = [replace(e, after=()) for e in graph.abilities]
    for wrong in (replace(rule.edge, bracketed=(rule.move.key,)), replace(rule.edge, occurrence=2)):
        assert bind_success(wrong, bare) == bare
    bound = bind_success(rule.edge, bare)
    assert bound == list(graph.abilities)
    assert all(a is b for a, b in zip(bound, bind_success(rule.edge, bound), strict=True))


def test_renaming_a_search_or_spelling_out_success_keeps_the_same_operations():
    from pipeline.transforms.strategy.benchmark_continuity import compare_graphs

    original = deck(linked()).traverse()
    for other in (linked(1, 2), linked(2, name='renamed'), linked()):
        delta = compare_graphs(original, deck(other).traverse())
        assert not delta.abilities.lost and not delta.abilities.gained and not delta.changed_evidence
        assert len(delta.abilities.matched) == len(original.abilities)


@pytest.mark.parametrize('explicit', [(), (1, 2)])
@pytest.mark.parametrize('keep', ['', 'search-library', 'card-revealed'])
def test_cleave_cannot_lose_or_gain_a_bracket_after_binding(explicit, keep):
    pair = linked(*explicit, keep=keep)
    g = deck(pair, pair)
    (rule,) = g.discover_regulations(proposal())
    assert isinstance(rule, Cleave)
    search, reveal = rule.search.key, rule.reveal.key
    expected = rule.edge.bracketed
    for markers in ((search,), (reveal,), (search, reveal), (reveal, search), (), (search, search), expected):
        altered = tuple(replace(e, bracketed=markers) if e is rule.edge else e for e in g.abilities)
        graph = replace(g, abilities=altered)
        assert bool(graph.discover_regulations(proposal())) is (markers == expected)
        assert graph.discover_regulations(proposal('1'))
    assert check(g, rule, LAND) is True


def test_election_requires_the_keyword_payment_and_its_complete_price():
    graph = deck(linked(1, 2), linked(1, 2))
    (rule,) = graph.discover_regulations(proposal())
    assert isinstance(rule, Cleave)
    edge = rule.edge
    assert edge.cost and edge.payment_id
    (sibling,) = graph.discover_regulations(proposal('1'))
    assert isinstance(sibling, Cleave)
    foreign = sibling.edge.payment_id
    cheap = edge.cost.model_copy(update={'mana': '{G}'})
    for other in (
        replace(edge, cost=None),
        replace(edge, cost=cheap),
        replace(edge, cost=cheap, source_clause='Cleave {G}'),
        replace(edge, cost=edge.cost.model_copy(update={'mana': '{1}{R}{R}{G}'})),
        replace(edge, cost=edge.cost.model_copy(update={'life': 2})),
        replace(edge, source_clause=None),
        replace(edge, evidence=''),
        replace(edge, mode='other'),
        replace(edge, route_index=1),
        replace(edge, payment_component=1),
        replace(edge, action_id=foreign, payment_id=foreign),
        replace(edge, payment_id=(0, 22)),
        replace(edge, payment_id=None),
        replace(edge, payment_id=rule.search.action_id),
        replace(edge, action_id=None),
        replace(edge, action_id=rule.search.action_id, payment_id=rule.search.action_id),
    ):
        changed = replace(graph, abilities=tuple(other if e is edge else e for e in graph.abilities))
        assert not changed.discover_regulations(proposal())
        assert not changed.discover_regulations(source=other)
        assert changed.discover_regulations(proposal('1'))
        altered = replace(rule, edge=other)
        assert check(changed, rule, OTHER, elected=True) is None
        assert check(changed, altered, OTHER, elected=True, spent=1, mana='{G}') is None
        with pytest.raises(ValueError):
            altered.price(elected=True)
    assert graph.discover_regulations(source=edge) == (rule,)
    assert check(graph, rule, OTHER, elected=True, mana='{G}', spent=1) is False
    assert check(graph, rule, OTHER, elected=True) is True
    assert check(graph, rule, LAND) is True


def test_cleave_payment_follows_its_source_across_keyword_order_and_branch_renaming():
    from pipeline.transforms.strategy.keyword_rules import KeywordUse
    from pipeline.transforms.strategy.tests.test_ability_compiler import BASE

    source, doc = linked(1, 2)
    source['oracle_text'] += '\nFlash'
    wire = doc.model_dump(by_alias=True)
    wire['keywords'].append(dict(BASE, line=3, keyword=KeywordUse(name='flash', clause='Flash').model_dump()))
    keywords = wire['keywords']
    for order in (keywords, keywords[::-1]):
        graph = deck((source, Extraction.model_validate(dict(wire, keywords=order))))
        assert not graph.gaps
        (rule,) = (r for r in graph.discover_regulations(proposal()) if isinstance(r, Cleave))
        (flash,) = (e for e in graph.abilities if e.property_name == 'flash')
        assert check(graph, rule, OTHER, elected=True) is True
        renamed = replace(rule.edge, branch='alternative')
        borrowed = replace(rule.edge, action_id=flash.action_id, payment_id=flash.action_id)
        changed = replace(graph, abilities=tuple(borrowed if e is rule.edge else e for e in graph.abilities))
        assert not changed.discover_regulations(source=borrowed)
        restored = replace(graph, abilities=tuple(renamed if e is rule.edge else e for e in graph.abilities))
        (current,) = restored.discover_regulations(source=renamed)
        assert isinstance(current, Cleave)
        assert check(restored, current, OTHER, elected=True) is True


@pytest.mark.parametrize('damage', ['split', 'missing', 'all-missing'])
def test_route_identity_is_local_but_its_partition_is_evidence(damage):
    import json

    from pipeline.transforms.strategy.benchmark_continuity import compare_graphs, snapshot

    graph = deck(linked(1, 2), linked(1, 2))
    (rule,) = graph.discover_regulations(proposal())
    assert isinstance(rule, Cleave)
    before = graph.traverse()

    def trial(change):
        def alter(edge):
            if edge.declaration is not rule.search.declaration or edge.position != 0:
                return edge
            if change == 'rename':
                return replace(edge, route_index=17)
            if change == 'all-missing' or (edge is rule.move and change == 'missing'):
                return replace(edge, route_index=None)
            if edge is rule.move and change == 'split':
                return replace(edge, route_index=17)
            return edge

        view = replace(graph, abilities=tuple(map(alter, graph.abilities)))
        current = view.traverse()
        delta = compare_graphs(before, current)
        assert compare_graphs(*json.loads(json.dumps([snapshot(before), snapshot(current)]))) == delta
        (sibling,) = view.discover_regulations(proposal('1'))
        assert isinstance(sibling, Cleave) and sibling.search.position == 1
        options = view.discover_regulations(proposal())
        if change == damage:
            assert not options
            assert delta.abilities.lost
            assert {snapshot(before)['refs'][i]['position'] for i in delta.abilities.lost} == {0}
        else:
            (option,) = options
            assert check(view, option, LAND)
            assert check(view, option, OTHER, elected=True)
            assert not delta.abilities.lost and not delta.abilities.gained

    trial('rename')
    trial(damage)
    trial('restore')


@pytest.mark.parametrize('explicit', [(), (1, 2)])
def test_search_and_reveal_agree_on_the_resolving_player(explicit):
    from pipeline.transforms.strategy.event_evidence import Observation
    from pipeline.transforms.strategy.tests.test_ability_compiler import watcher

    graph = deck(linked(*explicit), watcher('card-revealed', actor='opponent'))
    assert not graph.gaps
    (rule,) = graph.discover_regulations(proposal())
    assert isinstance(rule, Cleave)
    (listener,) = graph.select(Selector(1, 'draw-a-card'))
    facts = {
        'source': '0',
        'source_controller': 'you',
        'object': 'L',
        'object_owner': 'you',
        'origin': 'library',
        'token': False,
    }
    view = {'L': {'type_line': 'Basic Land — Forest'}}
    ok, found = graph.bind_pending(rule.search, Observation('search-library', dict(facts, actor='you'), view, view))
    assert ok is True

    def reveal(**extra):
        shown = replace(found, event='card-revealed', producer_key=rule.reveal.key, facts=facts | extra)
        outcome = graph.replace_pending(rule.reveal, shown, ())
        return outcome.permitted, graph.matches_outcome(listener, outcome)

    assert reveal(actor='you') == (True, False)
    assert reveal(actor='opponent')[0] is False
    assert reveal()[0] is None
    assert reveal(actor='you') == (True, False)
    assert check(graph, rule, LAND, elected=True, revealed=()) is True
