"""A cast can have three different quantities for X, generic cost and mana spent."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.action_values import ActionValues, action_values
from pipeline.transforms.strategy.casting_payments import assess
from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.provision_x import Resolution
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_action_values import whir
from pipeline.transforms.strategy.tests.test_wc_improvise import proposal
from pipeline.transforms.strategy.tests.test_wc_modify_x import native, spells
from pipeline.transforms.strategy.tests.test_wc_payment_ban import spell
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import cast


@pytest.fixture
def library(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    graph = deck(whir(), whir())
    assert not graph.gaps
    return graph


def pending(graph, choice: int | None = 3, spent: int | None = 4, position=0):
    (search,) = graph.select(Selector(position, 'search-library'))
    total = CastPaymentTotal('first', search.object_id, 'Ada', spent)
    use = action_values(graph, search, identity='first', actor='Ada', chosen_x=choice, payment=total)
    facts = {'actor': 'you', 'object': search.object_id}
    return Observation('spell-cast', facts, {}, cast_payment=total, announcement=use)


def pay(graph, event, *units, timing=True, **terms):
    action = cast(subject='0', actor='Ada', origin='hand', origin_player='Ada', mana_value=None, permanent_spell=False)
    return assess(graph, action, (), event, units, timing=timing, **terms)


def taps(graph, total):
    (tap,) = graph.select(Selector(0, 'became-tapped'))
    return tuple(replace(proposal(tap, name, tapped=False), cast_payment=total) for name in 'abcd')


def test_increase_does_not_change_the_search_or_mana_spent(library):
    event = pending(library)
    a, b, c, d = taps(library, event.cast_payment)
    units = (a, b, c, d, 'C', 'U', 'U', 'U')
    result = pay(library, event, *units, increase=2)
    assert (result.price, result.paid, result.route, result.permitted) == ('{5}{U}{U}{U}', True, True, True)
    assert result.spell is event and result.spell.cast_payment is not None
    assert result.spell.cast_payment.mana_spent == 4
    use = result.spell.announcement
    assert isinstance(use, ActionValues)
    assert (use.chosen_x, use.effective_x) == (3, 3)
    facts = dict(
        event.facts,
        actor='you',
        caster='Ada',
        cast_id='first',
        object='A',
        object_owner='you',
        origin='library',
        token=False,
    )
    for mv, expected in ((3, True), (4, False), (3, True)):
        snapshot = {'A': {'type_line': 'Artifact', 'cmc': mv}}
        search = replace(event, event='search-library', facts=facts, resolution=snapshot)
        assert library.bind_pending(use.edge, search)[0] is expected
    assert pay(library, event, *units).paid is False
    assert pay(library, event, *units, increase=2, reduction=2).paid is False
    assert pay(library, event, a, b, 'C', 'U', 'U', 'U', increase=2, reduction=2).permitted is True
    denied = pay(library, event, *units, timing=False, increase=2)
    assert (denied.paid, denied.route, denied.permitted) == (True, False, False)
    assert pay(library, event, *units, increase=2).permitted is True


def test_fixed_generic_unit_can_use_improvise_but_blue_cannot(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    graph = deck(spell('{1}{U}', ban=False, yard=False, methods=('Improvise',)))
    assert not graph.gaps
    receipt = CastPaymentTotal('first', '0', 'a', 1)
    event = Observation('spell-cast', {'actor': 'you', 'object': '0'}, {}, cast_payment=receipt)
    action = cast(subject='0', origin='hand', mana_value=None)
    tap = taps(graph, receipt)[0]
    tap = replace(tap, objects={'a': {'type_line': 'Artifact', 'colors': ['U']}})
    assert assess(graph, action, (), event, (tap, 'U'), timing=True).permitted is True
    assert assess(graph, action, (), event, ('U', tap), timing=True).paid is False
    assert assess(graph, action, (), event, (tap, 'U'), timing=True).paid is True


def test_allocation_needs_distinct_taps_and_one_cast_receipt(library):
    event = pending(library)
    total = event.cast_payment
    assert total is not None
    a, b, *_ = taps(library, total)
    (other,) = library.select(Selector(1, 'became-tapped'))

    def check(second, expected):
        result = pay(library, event, a, second, 'C', 'U', 'U', 'U')
        assert result.route is True and result.paid is expected and result.permitted is expected

    check(b, True)
    for changed in (
        replace(b, facts=dict(b.facts, object='a'), objects=a.objects),
        replace(b, producer_key=other.key),
        replace(b, facts=dict(b.facts, amount=2)),
        replace(b, facts=dict(b.facts, caster='Ben')),
        replace(b, facts=dict(b.facts, cast_id='other')),
        replace(b, facts=dict(b.facts, tapped=True)),
        replace(b, facts=dict(b.facts, object_controller='opponent')),
        replace(b, objects={'b': {'type_line': 'Creature'}}),
        replace(b, cast_payment=replace(total, cast_id='other')),
        replace(b, cast_payment=replace(total, mana_spent=3)),
    ):
        check(changed, False)
    check(replace(b, facts=dict(b.facts, tapped=None)), None)
    check(replace(b, cast_payment=None), None)
    check(replace(b, cast_payment=None, facts=dict(b.facts, cast_id='first', caster='Ada')), True)
    check(None, None)
    check(b, True)


def test_a_possible_route_or_a_total_alone_cannot_supply_x(library):
    event = pending(library)
    a, b, *_ = taps(library, event.cast_payment)
    units = (a, b, 'C', 'U', 'U', 'U')
    for attempt in (replace(event, announcement=None), pending(library, choice=None)):
        result = pay(library, attempt, *units)
        assert (result.route, result.paid, result.permitted) == (True, None, None)
    assert pay(library, event, *units, increase=None).paid is None
    assert pay(library, event, *units, reduction=None).paid is None
    assert pay(library, event, *units[:-1]).paid is False
    assert pay(library, event, *units, 'U').paid is False
    assert pay(library, event, a, 'C', 'U', b, 'U', 'U').paid is False
    assert pay(library, event, 'C', 'C', 'C', 'U', 'U', 'U').paid is False
    assert pay(library, event, *units).permitted is True


def test_matching_amount_cannot_import_x_from_another_cast(library):
    event = pending(library)
    total = event.cast_payment
    assert total is not None
    a, b, *_ = taps(library, total)
    use = event.announcement
    assert isinstance(use, ActionValues)
    for decoy in (
        replace(use, identity='other', payment=replace(total, cast_id='other')),
        replace(use, actor='Ben', payment=replace(total, caster='Ben')),
        replace(use, payment=replace(total, mana_spent=5)),
        pending(library, position=1).announcement,
        pending(deck(whir())).announcement,
    ):
        crossed = replace(event, announcement=decoy)
        assert pay(library, crossed, a, b, 'C', 'U', 'U', 'U').paid is False
    assert pay(library, event, a, b, 'C', 'U', 'U', 'U').permitted is True


def test_zero_and_repeated_symbols_use_the_choice_before_reductions_or_resolution(library):
    zero = pending(library, choice=0, spent=3)
    assert pay(library, zero, 'U', 'U', 'U').permitted is True
    graph = spells()
    edge = native(graph, 2)
    (bound,) = graph.provisions
    total = CastPaymentTotal('first', edge.object_id, 'you', 5)
    proof = Resolution(bound, edge, 'first', 'you')
    use = action_values(graph, edge, actor='you', identity='first', chosen_x=3, payment=total, resolved=(proof,))
    event = Observation(
        'spell-cast', {'actor': 'you', 'object': edge.object_id}, {}, announcement=use, cast_payment=total
    )
    action = cast(subject=edge.object_id, actor='you', origin='hand', origin_player='you', mana_value=None)
    result = assess(graph, action, (), event, ('C',) * 5, timing=True, increase=1, reduction=2)
    assert (use.chosen_x, use.effective_x, result.price, result.permitted) == (3, 6, '{5}', True)


@pytest.mark.parametrize('missing', ['cast', 'choice', 'amount'])
def test_omitted_total_cannot_hide_a_conflicting_receipt(library, missing):
    event = pending(library)
    total = event.cast_payment
    assert total is not None
    a, b, *_ = taps(library, total)
    hidden = pending(library, spent=None)
    if missing == 'cast':
        unbound = replace(event, cast_payment=None)
        assert pay(library, unbound, a, b, 'C', 'U', 'U', 'U').paid is None
        event = replace(unbound, facts=dict(event.facts, cast_id='first'))
    elif missing == 'choice':
        event = replace(event, announcement=hidden.announcement)
    else:
        event = hidden
    assert pay(library, event, a, b, 'C', 'U', 'U', 'U').paid is True
    for crossed in (replace(total, caster='Ben'), replace(total, mana_spent=3)):
        other = replace(b, cast_payment=crossed)
        assert pay(library, event, a, other, 'C', 'U', 'U', 'U').paid is False
    if missing != 'amount':
        assert pay(library, event, 'C', 'C', 'C', 'U', 'U', 'U').paid is False
    assert pay(library, event, a, b, 'C', 'U', 'U', 'U').paid is True
