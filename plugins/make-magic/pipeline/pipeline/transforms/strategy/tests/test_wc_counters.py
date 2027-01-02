"""One supplied holder balance controls eligibility and the exact debit at resolution."""

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy.cel_program import HISTORICAL_INPUT
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet, ref
from pipeline.transforms.strategy.tests.test_cost_events import BASE, PUT, TAP
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_transform_land_faces import MAP
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect
from pipeline.transforms.strategy.tests.test_wc_payment_contract import activate
from pipeline.transforms.strategy.tests.test_wc_resolution_checks import amulet, check

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical holder evidence')
CHARGE = 'holder.counters["charge"] >= 4'
ALL = {'from': 'holder', 'property': 'counters', 'kind': 'charge'}
FACTS = {'object': '0', 'actor': 'you', 'stack_identity': 'resolution-a', 'choice': 'accept'}


def test_after_placement_one_offer_reads_the_exact_balance_for_both_results():
    from pipeline.transforms.strategy.ability_contract import Extraction

    definitions = Extraction.model_json_schema()['$defs']
    (example,) = definitions['ResultGuard']['properties']['condition']['examples']
    quantities = definitions['PlacementResult']['properties']['quantity']['examples']
    quantity = next(item for item in quantities if item == ALL)
    assert example == CHARGE
    graph = amulet(condition=example, quantity=quantity)
    assert not graph.gaps
    (put,) = graph.select(Selector(0, 'counter-placed'))
    (remove,) = graph.select(Selector(0, 'counter-removed'))
    (turn,) = graph.select(Selector(0, 'permanent-transformed'))
    assert remove.optional_choice == turn.optional_choice and remove.optional_choice
    assert graph.dependency_roles(turn) == {'choice': (remove,)}
    before = {'0': {'counters': {'charge': 9}}}
    placed = graph.replace_pending(put, Observation('counter-placed', FACTS, before), ())
    assert placed.observed and placed.observed.facts['amount'] == 1
    for edge in (remove, turn):
        assert edge.output
        event = edge.output.event
        for n, want in [
            (0, False),
            (3, False),
            (4, True),
            (5, True),
            (None, None),
            (True, None),
            (-1, None),
            ('5', None),
        ]:
            current = {'0': {'counters': {'charge': n, 'landmark': 12}}}
            outcome = graph.replace_pending(edge, Observation(event, FACTS, before, current), ())
            assert outcome.permitted is want
            if want and edge is remove:
                assert outcome.observed
                assert outcome.observed.facts['amount'] == n
            if not want:
                assert outcome.observed is None
        state = {'counters': {'charge': 5}}
        for snapshot in [
            None,
            {},
            {'other': state},
            {'0': {'counters': {'landmark': 5}}},
            {'0': {'charge_counters': 5}},
            {'0': {'counter_kind': 'charge', 'counter_count': 5}},
            {'0': dict(state, charge_counters=3)},
            {'0': dict(state, counter_kind='charge', counter_count=3)},
            {'0': dict(state, stack_identity='resolution-b')},
        ]:
            assert graph.bind_pending(edge, Observation(event, FACTS, before, snapshot))[0] is None
        for patch in [{'choice': 'decline'}, {'source': 'other'}, {'object': 'other'}]:
            assert graph.bind_pending(edge, Observation(event, FACTS | patch, before, {'0': state}))[0] is False
        for patch in [{'charge_counters': 3}, {'counter_kind': 'charge', 'counter_count': 3}]:
            assert graph.bind_pending(edge, Observation(event, FACTS | patch, before, {'0': state}))[0] is None
    for patch in [{'amount': 4}, {'quantity': 1}, {'counter_kind': 'landmark'}]:
        assert (
            graph.bind_pending(
                remove, Observation('counter-removed', FACTS | patch, {}, {'0': {'counters': {'charge': 5}}})
            )[0]
            is False
        )


def test_treasure_map_landmarks_are_independent_of_charges_and_the_amount_placed():
    # Isolate the placement and compulsory debit from scry, transformation and token creation.
    source = card(MAP[1], MAP[2], MAP[5])
    holder: dict = {'subject': ref('self'), 'counter_kind': 'landmark', 'placer': None}
    put = effect(event='counter-placed', quantity=1, optional=False, **holder)
    remove_all = effect(
        event='counter-removed',
        quantity=dict(ALL, kind='landmark'),
        optional=False,
        requires=[check('holder.counters["landmark"] >= 3')],
        conditions=['if there are three or more landmark counters on it'],
        **holder,
    )
    action = dict(
        ACTION, kind='activated', participants=[], cost=dict(BASE, mana='{1}', events=[TAP]), effects=[put, remove_all]
    )
    graph = deck((source, packet(action, unsupported=[{'line': 1, 'reason': 'Only the counter instructions.'}])))
    (remove,) = graph.select(Selector(0, 'counter-removed'))
    for n, want in [(2, False), (3, True), (7, True), (None, None)]:
        current = {'0': {'counters': {'landmark': n, 'charge': 8}}}
        pending = Observation('counter-removed', {'object': '0', 'actor': 'you'}, {}, current)
        possible, bound = graph.bind_pending(remove, pending)
        assert possible is want
        if want:
            assert bound.facts['amount'] == n


def test_cost_is_a_fixed_debit_on_the_paying_snapshot():
    text = 'Remove two +1/+1 counters from this creature: Draw a card.'
    fee = dict(BASE, events=[dict(PUT, event='counter-removed', counter_kind='+1/+1', quantity=2)])
    graph = deck((card('Mindless Automaton', 'Artifact Creature — Construct', text), packet(activate(fee))))
    (debit,) = graph.payment_components
    for n, want in [(1, False), (5, True), (None, None)]:
        facts = {'object': '0', 'actor': 'you', 'counter_kind': '+1/+1', 'amount': 2, 'origin': 'battlefield'}
        use = Observation(
            'counter-removed', facts, {'0': {'counters': {'+1/+1': n}}}, {'0': {'counters': {'+1/+1': 10}}}
        )
        result = graph.replace_pending(debit, use, ())
        assert result.permitted is want
        if want:
            assert result.observed and result.observed.facts['amount'] == 2


def test_closed_kinds_and_holder_scope_and_offline_aliases():
    ev.Test.model_validate(check('holder.counters["+1/+1"] >= 1'))
    with pytest.raises(ValidationError):
        ev.Guard.model_validate(check(CHARGE)['guard'])
    for bad in [
        'holder.counters["chagre"] >= 1',
        'holder.counters[event.counter_kind] > 1',
        'holder.counters == holder.counters',
        '[1][0] == event.amount',
    ]:
        with pytest.raises(ValidationError):
            ev.Test.model_validate(check('true || ' + bad))
    for old in ['event.charge_counters >= 4', 'event.counter_kind == "charge" && event.counter_count >= 4']:
        with pytest.raises(ValidationError):
            ev.Test.model_validate(check(old))
        ev.Test.model_validate(check(old), context=HISTORICAL_INPUT)
    for patch in [{'snapshot': 'objects'}, {'slot': 'source'}]:
        with pytest.raises(ValidationError):
            ev.Test.model_validate(dict(check(CHARGE), guard=check(CHARGE)['guard'] | patch))
    with pytest.raises(ValidationError):
        ev.Test.model_validate(check(CHARGE, 'trigger'))
    base = effect(event='counter-removed', quantity=ALL, subject=ref('self'), counter_kind='charge', placer=None)
    ev.PlacementResult.model_validate(base)
    for patch in [
        {'event': 'counter-placed'},
        {'subject': ref('trigger')},
        {'counter_kind': 'landmark'},
        {'quantity': dict(ALL, kind='chagre')},
    ]:
        with pytest.raises(ValidationError):
            ev.PlacementResult.model_validate(base | patch)


def test_unrelated_snapshot_or_declined_offer_cannot_be_repaired_by_a_proposed_amount():
    graph = amulet(quantity=ALL)
    (remove,) = graph.select(Selector(0, 'counter-removed'))
    for patch, state, expected in [
        ({}, {}, None),
        ({'choice': 'decline'}, {}, False),
        ({'counter_kind': 'landmark'}, {}, False),
        ({'activation_id': 'a'}, {'counters': {'charge': 5}, 'activation_id': 'b'}, None),
        ({}, {'counters': {'charge': 5}, 'holder': 'another'}, None),
        ({'counters': {'charge': 4}}, {'counters': {'charge': 5}}, None),
        ({}, {'counters': {'charge': 5}, 'stack_identity': 'resolution-a'}, True),
    ]:
        pending = Observation('counter-removed', dict(FACTS, amount=5) | patch, {}, {'0': state})
        result = graph.replace_pending(remove, pending, ())
        assert result.permitted is expected
        assert bool(result.observed) is (expected is True)


def test_checked_literal_keys_keep_partial_evidence_and_wide_integers():
    from pipeline.transforms.strategy.cel_program import compile_condition
    from pipeline.transforms.strategy.typed_guards import PredicateContext

    source = """holder.counters['+1/+1'] > holder.counters["charge"]"""
    bound = compile_condition(source)
    assert bound.names == {'holder.counters["+1/+1"]', 'holder.counters["charge"]'}
    current = {'0': {'counters': {'+1/+1': 2**80 + 1, 'charge': 2**80}}}
    context = PredicateContext({'source': '0', 'object': 'other'}, {}, current)
    assert bound.evaluate(context) is True
    current['0']['counters'].pop('charge')
    assert bound.evaluate(context) is None
    assert compile_condition(source + ' || holder.counters["+1/+1"] >= 1').evaluate(context) is True


def test_damage_uses_current_stock_for_the_recipient_and_keeps_an_independent_hit():
    from pipeline.transforms.strategy.tests.test_damage_rules import events
    from pipeline.transforms.strategy.tests.test_wc_damage_counters import hit, removal

    graph = deck(removal())
    for evidence, expected in [
        ({}, [('counter-removed', 'loyalty', 2)]),
        ({'counter_kind': 'loyalty', 'counter_count': 3}, []),
    ]:
        pending = hit(
            'Planeswalker', victim_type='planeswalker', card={'counters': {'loyalty': 2, 'charge': 5}}, **evidence
        )
        outcome = graph.external_damage(pending, ())
        assert outcome.observed and outcome.observed.facts['amount'] == 3
        assert events(outcome) == expected


def test_selected_recipient_cannot_be_rebound_as_the_holder():
    from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
    from pipeline.transforms.strategy.tests.test_wc_participant_contract import spell

    source = card('Battlegrowth', 'Instant', 'Put a +1/+1 counter on target creature.')
    for checks in ([], [check(CHARGE, 'chosen')]):
        put = effect(
            event='counter-placed',
            subject=ref('chosen'),
            counter_kind='+1/+1',
            quantity=1,
            placer=None,
            optional=False,
            requires=checks,
        )
        graph = deck((source, packet(spell([named(targeting=True)], put))))
        assert bool(graph.gaps) == bool(checks)
        assert bool(graph.select(Selector(0, 'counter-placed'))) is (not checks)


def test_verified_charge_guards_migrate_offline_without_guessing_a_bearer_or_a_quantity():
    from copy import deepcopy

    from pipeline.transforms.strategy.ability_migration import migrate_counter_reads

    old = 'event.charge_counters >= 4'
    band = {'kind': 'charge-counters', 'clause': '4+', 'condition': old}
    archived = {'abilities': [{'requires': [band], 'effects': [{'requires': [check(old)], 'quantity': 1}]}]}
    original = deepcopy(archived)
    updated = migrate_counter_reads(archived)
    assert archived == original
    assert updated == {
        'abilities': [
            {'requires': [dict(band, condition=CHARGE)], 'effects': [{'requires': [check(CHARGE)], 'quantity': 1}]}
        ]
    }
    assert migrate_counter_reads(updated) == updated
    unrelated = {'guards': [check(old, 'trigger'), check(old)['guard'], dict(band, kind='players-lost')]}
    assert migrate_counter_reads(unrelated) == unrelated
    spaced = 'event . charge_counters > 3'
    assert migrate_counter_reads(check(spaced)) == check('holder.counters["charge"] > 3')
