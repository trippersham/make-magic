"""Independent expectations over admitted public card fixtures and the application graph."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import benchmark_contract as grade
from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.card_extraction import replay_card_edges
from pipeline.transforms.strategy.engine_report import identify_engines
from pipeline.transforms.strategy.graph_observation import Selector, check_absence, compile_graph, inspect_card, observe
from pipeline.transforms.strategy.tests.test_additional_costs import DANCE, dance
from pipeline.transforms.strategy.tests.test_instructions import Author, action, card, end
from pipeline.transforms.strategy.tests.test_response_contract import PROTECT, response


def test_unreviewed_claims_cannot_excuse_a_miss_or_count_as_an_extra():
    draw = (1, 'out', 'draw-a-card')
    extra = (1, 'out', 'discard')
    missing = (1, 'pay', 'm')
    outside = (2, 'out', 'mana-produced')
    got = frozenset((draw, extra, outside))
    want = frozenset((draw, missing))

    delta = grade.score(got, want, reviewed=lambda claim: claim[0] == 1)
    assert delta.matched == {draw}
    assert delta.extra == {extra}
    assert delta.missed == {missing}
    assert delta.unreviewed == {outside}
    assert delta.precision_bounds == (1 / 3, 2 / 3)
    rejected = grade.score(frozenset(), want, reviewed=lambda _: True)
    assert rejected.missed == want and rejected.precision_bounds is None


@pytest.mark.parametrize('bad', [(0, 'in', 'draw-a-card'), (1, 'other', 'draw-a-card'), (1, 'out', '')])
def test_bad_claim_invalidates_the_comparison(bad):
    with pytest.raises(ValueError):
        grade.score(frozenset({bad}), frozenset(), reviewed=lambda _: True)


ENTRY = 'permanent-enters-battlefield'
ENTER = 'creature-enters-battlefield'
LEAVE = 'permanent-leaves-battlefield'
DRAW = 'draw-a-card'
EXILE = 'card-exiled'
TARGET = 'became-target'


def hunter_fixture(path, *, references=('gone',), name='gone', reverse=False, fragment='t:creature', sibling=False):
    """Minimal printed clauses. The two listeners differ in permanent type."""
    hunter = card(
        'Fiend Hunter',
        'Creature',
        'When this creature enters, you may exile another target creature.\n'
        'When this creature leaves the battlefield, return the exiled card '
        "to the battlefield under its owner's control.",
    )
    strix = card('Baleful Strix', 'Artifact Creature', 'When this creature enters, draw a card.')
    gift = card('Angelic Gift', 'Enchantment — Aura', 'When this Aura enters, draw a card.')
    cards = [hunter, strix, gift]
    if reverse:
        cards.reverse()
    guard = [{'bind': {'object': {'ne': '$source'}}}]
    select = end(TARGET, 'deck', fragment, origin='battlefield', guards=guard)
    exile = end(EXILE, 'deck', fragment, 'either', origin='battlefield', guards=guard)
    first = action(select, kind='triggered', trigger=end(ENTER, 'self'), targets=True, single_target=True)
    first['effects'][0]['result_id'] = 'chosen'
    first['effects'].append({'output': exile, 'result_id': name, 'relation': {'from': ['chosen']}})
    restore = action(
        end(ENTRY, 'deck', actor='either', origin='exile', guards=[{'bind': {'object_owner': '$actor'}}]),
        kind='triggered',
        trigger=end(LEAVE, 'self'),
        line=2,
        targets=False,
    )
    if references:
        restore['effects'][0]['relation'] = {'from': list(references)}

    if sibling:
        restore['effects'].append({'output': restore['effects'][0]['output'], 'relation': 'independent'})

    def draw(event):
        return action(end(DRAW, 'player'), trigger=end(event, 'self'), kind='triggered', targets=False)

    author = Author(**{'Fiend Hunter': [first, restore], 'Baleful Strix': [draw(ENTER)], 'Angelic Gift': [draw(ENTRY)]})
    records = replay_card_edges(cards, backend=author, model_id='fixture', store_dir=path)
    return cards, records


@pytest.mark.parametrize(
    ('references', 'name', 'reverse', 'expected', 'gift'),
    [
        (('gone',), 'gone', False, 'supported', 'incompatible'),
        (('saved',), 'saved', True, 'supported', 'incompatible'),
        ((), 'gone', False, 'mismatch', 'supported'),
        (('chosen',), 'gone', False, 'mismatch', 'incompatible'),
        (('chosen', 'gone'), 'gone', False, 'mismatch', 'incompatible'),
    ],
)
def test_exile_is_required_even_when_the_graph_still_excludes_gift(tmp_path, references, name, reverse, expected, gift):
    """The same downstream path set can mask the wrong supplier."""
    cards, records = hunter_fixture(tmp_path, references=references, name=name, reverse=reverse)
    deck = compile_graph(cards, records, set(load_assets().events))
    pos, aura = (2, 0) if reverse else (0, 2)
    via = Selector(pos, ENTRY, line=2, trigger=LEAVE, origin='exile')
    prior = Selector(pos, EXILE, line=1, trigger=ENTER)
    assert grade.operation(deck, replace(prior, event=TARGET)) == 'supported'
    assert grade.operation(deck, prior) == 'supported'
    assert grade.dependency(deck, via, prior) == expected
    assert grade.dependency(deck, via, replace(prior, line=2)) != 'supported'
    assert grade.dependency(deck, replace(via, line=1), prior) == 'missing'

    def check(i):
        return observe(deck, via, Selector(i, DRAW, trigger_subject='self'), participant=i)

    graph = identify_engines({'cards': cards}, store_dir=tmp_path).conditional
    strix = check(1)
    assert grade.matches(strix, 'supported')
    assert all(witness in graph.paths for witness in strix.witnesses)
    answer = check(aura)
    assert answer.status == gift
    assert {
        p.position for p in graph.paths if via.matches(p.source) and p.target.output and p.target.output.event == DRAW
    } == ({1, aura} if gift == 'supported' else {1})
    assert grade.matches(answer, 'incompatible') == (gift == 'incompatible')
    assert not grade.matches(answer, 'absence')


def test_withholding_listener_and_restoring_cannot_create_exclusion_credit(tmp_path):
    cards, records = hunter_fixture(tmp_path)

    def check(data):
        deck = compile_graph(cards, data, set(load_assets().events))
        return observe(deck, Selector(0, ENTRY, line=2), Selector(2, DRAW, trigger_subject='self'), participant=2)

    before = check(records)
    assert grade.matches(before, 'incompatible')
    for card_index in (0, 2):
        remaining = dict(records)
        del remaining[cards[card_index]['oracle_id']]
        result = check(remaining)
        assert result.status == 'missing'
        assert not grade.matches(result, 'incompatible') and not grade.matches(result, 'absence')
    assert check(records) == before


def test_missing_power_is_unresolved_and_an_empty_rejection_is_invalid(tmp_path):
    cards, records = hunter_fixture(tmp_path, fragment='pow>=3')
    deck = compile_graph(cards, records, set(load_assets().events))
    result = observe(deck, Selector(0, ENTRY, line=2), Selector(1, DRAW), participant=1)
    assert result.status == 'unknown'
    assert not grade.matches(result, 'incompatible')
    assert not grade.matches(result, 'absence')
    with pytest.raises(ValueError):
        grade.matches(replace(result, status='incompatible', excluded=(), unresolved=()), 'incompatible')


def test_only_an_independently_bounded_search_establishes_absence(tmp_path):
    source = card('Sweep', 'Sorcery', 'Destroy all creatures.')
    destroy = action(
        end('permanent-destroyed', 'deck', 't:creature', 'either', origin='battlefield'), kind='spell', targets=False
    )
    record = replay_card_edges([source], backend=Author(Sweep=[destroy]), model_id='fixture', store_dir=tmp_path)[
        'Sweep'
    ]
    deck = inspect_card(source, record, set(load_assets().events))
    query = Selector(0, TARGET, line=1)
    scope = Selector(0, 'permanent-destroyed', line=1, kind='spell')
    assert grade.operation(deck, query) == 'missing'
    proof = check_absence(deck, query, required=(scope,))
    assert grade.matches(proof, 'absence') and not grade.matches(proof, 'incompatible')
    assert not grade.matches(check_absence(deck, query, required=()), 'absence')
    assert not grade.matches(check_absence(deck, query, required=(replace(scope, line=2),)), 'absence')


def test_permissive_sibling_defeats_a_response_restriction(tmp_path):
    cards = [
        card('Rebuff the Wicked', 'Instant', PROTECT),
        card('Tap', 'Instant', 'Tap target creature.'),
        card('Body', 'Creature'),
        card('Rival', 'Creature'),
    ]
    counter = response(PROTECT, 'counter', 'spell', 'spell-countered', controlled='')
    target = action(end(TARGET, 'deck', 't:creature'), kind='spell', targets=True, single_target=True)
    records = replay_card_edges(
        cards,
        backend=Author(**{'Rebuff the Wicked': [counter], 'Tap': [target]}),
        model_id='fixture',
        store_dir=tmp_path,
    )
    deck = compile_graph(cards, records, set(load_assets().events), opposing_targeters=frozenset({1, 3}))
    query = Selector(0, 'spell-countered', line=1)
    (aim,) = deck.select(Selector(1, TARGET))
    (qualified,) = deck.select(query)
    graph = deck.traverse()
    assert graph.response(qualified, aim, target=2).possible is True
    assert graph.response(qualified, aim, target=3).possible is False

    def protected(ability):
        rule = ability.response
        return rule is not None and rule.operation == 'counter' and rule.kind == 'spell' and rule.controlled == ''

    assert grade.restriction(deck, query, protected) == 'supported'
    # The reader rejects this omission at admission. Inject it after compilation
    # so the grader must also catch a regression introduced during derivation.
    unrestricted = replace(qualified, response=None)
    for alternatives in ((unrestricted,), (qualified, unrestricted), (unrestricted, qualified)):
        mutated = replace(deck, abilities=(*alternatives, aim))
        assert grade.restriction(mutated, query, protected) == 'mismatch'
    assert grade.restriction(replace(deck, abilities=(aim,)), query, protected) == 'missing'


@pytest.mark.parametrize('references', [('gone',), (), ('chosen',)])
def test_frozen_and_corrected_questions_on_identical_observations(tmp_path, references):
    cards, records = hunter_fixture(tmp_path, references=references)
    snap = inspect_card(cards[0], records[cards[0]['oracle_id']], set(load_assets().events))
    views = grade.project(snap)
    basic = frozenset({(1, 'in', ENTRY), (1, 'out', EXILE), (2, 'in', LEAVE), (2, 'out', ENTRY)})
    linked = frozenset(
        {
            (1, 'in', f'{ENTRY}.y.s'),
            (1, 'out', f'{EXILE}.a.d|{ENTRY}.y.s|-'),
            (2, 'in', f'{LEAVE}.y.s'),
            (2, 'out', f'{ENTRY}.a.d|{LEAVE}.y.s|-'),
        }
    )
    for claims, key, target in ((views.basic, basic, TARGET), (views.linked, linked, f'{TARGET}.y.d|{ENTRY}.y.s|-')):
        addition = (1, 'out', target)
        frozen = grade.score(claims, key, reviewed=lambda _: True)
        assert frozen.matched == key and frozen.extra == {addition} and not frozen.missed
        corrected = grade.score(claims, key | {addition}, reviewed=lambda _: True)
        assert corrected.matched == claims and not corrected.missed and not corrected.extra
    assert (grade.dependency(snap, Selector(0, ENTRY), Selector(0, EXILE)) == 'supported') == (references == ('gone',))


def test_paid_results_count_once_and_mode_costs_stay_on_their_lines(tmp_path):
    cards = [
        card('Paid', 'Artifact', '{T}, Sacrifice a creature: Draw a card and gain 1 life.'),
        card('Modes', 'Sorcery', DANCE, mana_cost='{1}{G}'),
    ]
    paid = action(end(DRAW, 'player'), cost={'tap': True, 'sacrifice': 't:creature'}, kind='activated')
    paid['effects'].append({'output': end('lifegain', 'player')})
    records = replay_card_edges(
        cards, backend=Author(Paid=[paid], Modes=[dance()]), model_id='fixture', store_dir=tmp_path
    )
    deck = compile_graph(cards, records, set(load_assets().events))
    views = grade.project(deck)
    prices = {(1, 'pay', 'f'), (1, 'pay', 't')}
    assert views.basic == prices | {(1, 'out', DRAW), (1, 'out', 'lifegain')}
    assert views.linked == prices | {(1, 'out', 'draw-a-card.y.p|-|ft'), (1, 'out', 'lifegain.y.p|-|ft')}
    modes = grade.project(deck, position=1)
    assert {c for c in modes.basic if c[1] == 'pay'} == {(2, 'pay', 'm'), (3, 'pay', 'm')}
    assert (2, 'out', 'land-enters-battlefield.y.d|-|m') in modes.linked


def test_listener_free_selection_is_visible_but_outside_frozen_scope(tmp_path):
    from pipeline.transforms.strategy.tests.test_corpus_properties import keyword

    aura = card('Link', 'Enchantment — Aura', 'Enchant creature')
    record = replay_card_edges(
        [aura], backend=Author(Link=[keyword('enchant', 'Enchant creature')]), model_id='fixture', store_dir=tmp_path
    )['Link']
    snap = inspect_card(aura, record, set(load_assets().events))
    assert grade.operation(snap, Selector(0, TARGET, line=1)) == 'supported'
    views = grade.project(snap)
    assert views.basic == {(1, 'out', 'property:enchant')}
    assert views.additional_basic == {(1, 'out', TARGET), (1, 'out', 'permanent-attached')}
    assert views.additional_linked == {(1, 'out', 'became-target.y.d|-|-'), (1, 'out', 'permanent-attached.a.d|-|-')}


def test_payment_departure_and_an_independent_return_are_distinct(tmp_path):
    """A paid return supplies a departure to the graph, but only a price to the archive."""
    from pipeline.transforms.strategy.tests.test_return_payment import COST, PRICE

    source = card(
        'Device',
        'Artifact',
        f"{PRICE}: Take an extra turn after this one.\n{{T}}: Return target creature to its owner's hand.",
    )
    paid = action(end('extra-turn', 'player'), kind='activated', cost=COST)
    bounce = action(
        end('permanent-returned', 'deck', 't:creature', 'either', origin='battlefield'),
        line=2,
        kind='activated',
        cost={'tap': True},
    )
    record = replay_card_edges([source], backend=Author(Device=[paid, bounce]), model_id='fixture', store_dir=tmp_path)[
        'Device'
    ]
    deck = inspect_card(source, record, set(load_assets().events))
    assert grade.operation(deck, Selector(0, LEAVE, line=1)) == 'supported'
    views = grade.project(deck)
    assert (2, 'out', LEAVE) in views.basic
    assert (1, 'out', LEAVE) not in views.basic
    assert (1, 'out', 'permanent-returned') not in views.basic
    assert (1, 'out', 'extra-turn.y.p|-|brt') in views.linked
    assert grade.project(replace(deck, abilities=deck.abilities[::-1])) == views


def test_unresolved_supplier_and_bypassing_sibling_cannot_prove_necessity(tmp_path):
    cards, records = hunter_fixture(tmp_path)
    deck = inspect_card(cards[0], records[cards[0]['oracle_id']], set(load_assets().events))
    via = Selector(0, ENTRY, line=2)
    prior = Selector(0, EXILE, line=1)
    incomplete = replace(deck, abilities=tuple(a for a in deck.abilities if not prior.matches(a)))
    assert grade.dependency(incomplete, via, prior) == 'unknown'
    assert grade.dependency(deck, via, prior) == 'supported'
    assert grade.restriction(deck, via, lambda _: None) == 'unknown'
    assert grade.restriction(deck, via, lambda _: True) == 'supported'
    cards, records = hunter_fixture(tmp_path / 'sibling', sibling=True)
    mixed = compile_graph(cards, records, set(load_assets().events))
    assert grade.dependency(mixed, via, prior) == 'mismatch'
    assert grade.matches(observe(mixed, via, Selector(2, DRAW), participant=2), 'supported')
    assert grade.project(mixed) == grade.project(deck)


def test_equivalent_self_entries_preserve_both_views_and_witnesses(tmp_path):
    def evaluate(path, event):
        source = card('Body', 'Creature', 'When this creature enters, draw a card.')
        draw = action(end(DRAW, 'player'), trigger=end(event, 'self'), kind='triggered', targets=False)
        record = replay_card_edges([source], backend=Author(Body=[draw]), model_id='fixture', store_dir=path)['Body']
        deck = inspect_card(source, record, set(load_assets().events))
        result = observe(deck, Selector(0, ENTER), Selector(0, DRAW, trigger_subject='self'), participant=0)
        assert grade.matches(result, 'supported')
        return grade.project(deck)

    assert evaluate(tmp_path / 'specific', ENTER) == evaluate(tmp_path / 'general', ENTRY)


@pytest.mark.parametrize('removed', [EXILE, TARGET])
def test_absence_and_exclusion_need_the_complete_return_chain(tmp_path, removed):
    cards, records = hunter_fixture(tmp_path)
    deck = compile_graph(cards, records, set(load_assets().events))
    via = Selector(0, ENTRY, line=2)
    prior = Selector(0, removed, line=1)

    def check(snapshot, complete):
        search = check_absence(snapshot, Selector(0, DRAW, line=2), required=(via,))
        gift = observe(snapshot, via, Selector(2, DRAW), participant=2)
        assert grade.matches(search, 'absence') is complete
        assert grade.matches(gift, 'incompatible') is complete
        if not complete:
            assert search.status == gift.status == 'unknown'

    check(deck, True)
    broken = replace(deck, abilities=tuple(a for a in deck.abilities if not prior.matches(a)))
    check(broken, False)
    check(replace(broken, abilities=deck.abilities[::-1]), True)


def test_only_the_checked_assignment_can_supply_exclusions(tmp_path):
    cards, records = hunter_fixture(tmp_path)
    deck = compile_graph(cards, records, set(load_assets().events))
    graph = identify_engines({'cards': cards}, store_dir=tmp_path).conditional
    via = Selector(0, ENTRY, line=2)
    strix = observe(deck, via, Selector(1, DRAW), participant=1)
    gift = observe(deck, via, Selector(2, DRAW), participant=2)
    assert grade.matches(strix, 'supported') and grade.matches(gift, 'incompatible')
    assert strix.witnesses and all(p in graph.paths for p in strix.witnesses)
    decisions = []
    assert deck.traverse(on_failure=lambda path, result: decisions.append((path, result))) == graph
    assert gift.excluded and all((p, False) in decisions and p not in graph.paths for p in gift.excluded)
    for forged in (
        replace(strix, status='incompatible', witnesses=(), excluded=strix.witnesses),
        replace(strix, status='incompatible', witnesses=(), excluded=gift.excluded),
        replace(gift, excluded=strix.witnesses),
    ):
        with pytest.raises(ValueError):
            grade.matches(forged, 'incompatible')


def test_a_found_operation_cannot_be_relabelled_as_checked_absence(tmp_path):
    cards, records = hunter_fixture(tmp_path)
    deck = compile_graph(cards, records, set(load_assets().events))
    found = check_absence(deck, Selector(0, EXILE, line=1), required=(Selector(0, TARGET, line=1),))
    assert grade.matches(found, 'supported')
    with pytest.raises(ValueError):
        grade.matches(replace(found, status='absence'), 'absence')
