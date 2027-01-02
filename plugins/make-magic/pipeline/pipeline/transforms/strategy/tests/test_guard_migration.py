"""Offline upgrades preserve the scope of each restriction on an occurrence."""

from copy import deepcopy

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy.ability_migration import migrate_guards, migrate_values
from pipeline.transforms.strategy.ability_participants import Guard
from pipeline.transforms.strategy.guard_migration import legacy_condition


def archived(*rules, **changes):
    wire = {'fragment': '', 'slot': 'object', 'snapshot': 'objects', 'bind': list(rules), 'mv_above': None}
    return wire | changes


def test_nested_guards_keep_evidence_and_live_admission_stays_strict():
    comparison = {'fact': 'object_owner', 'op': 'eq', 'value': '$actor'}
    old = archived(comparison, fragment='t:creature', snapshot='resolution')
    action = {'sacrifice_guards': [old], 'conditions': ['If you do'], 'line': 3}
    token = {'check': [{'guard': archived(slot='source', fragment='t:artifact')}], 'guards': [old]}
    packet = {'abilities': [action], 'tokens': [{'token': {'abilities': [token]}}]}
    original = deepcopy(packet)
    with pytest.raises(ValidationError):
        Guard.model_validate(old)
    new = migrate_guards(packet)
    assert original == packet and migrate_guards(new) == new
    expected = {
        'fragment': 't:creature',
        'snapshot': 'resolution',
        'slot': 'object',
        'condition': 'event.object_owner == event.actor',
    }
    assert new['abilities'] == [{**action, 'sacrifice_guards': [expected]}]
    (nested,) = new['tokens'][0]['token']['abilities']
    assert nested['guards'] == [expected]
    assert nested['check'][0]['guard'] == {
        'fragment': 't:artifact',
        'slot': 'source',
        'snapshot': 'objects',
        'condition': None,
    }
    assert migrate_values(packet) == new


def test_membership_checks_independent_alternatives_and_preserves_other_requirements():
    wire = archived(
        {'fact': 'actor', 'op': 'in', 'value': ['$object_owner', 'you']},
        {'fact': 'token', 'op': 'eq', 'value': False},
    )
    guard = Guard.model_validate(migrate_guards(wire)).as_guard()
    assert guard.condition == legacy_condition({'actor': {'in': ['$object_owner', 'you']}, 'token': False})
    assert guard.check({'actor': 'you', 'token': False}, {}) is True
    assert guard.check({'actor': 'opponent', 'token': False}, {}) is None
    assert guard.check({'actor': 'opponent', 'object_owner': 'opponent', 'token': True}, {}) is False
    assert guard.check({'actor': 'opponent', 'object_owner': 'you', 'token': False}, {}) is False
    assert guard.check({'actor': 'opponent', 'object_owner': 'opponent', 'token': False}, {}) is True


def test_counter_threshold_is_strict_and_uses_the_selected_snapshot():
    wire = archived(snapshot='resolution', mv_above='counters')
    guard = Guard.model_validate(migrate_guards(wire)).as_guard()
    assert guard.condition == 'candidate.resolution.mana_value > event.counters'
    objects = {'a': {'cmc': 5}}
    resolution = {'a': {'cmc': 2}, 'b': {'cmc': 5}}
    facts = {'source': 'b', 'object': 'a', 'counters': 1}
    assert guard.check(facts, objects, resolution) is True
    assert guard.check({**facts, 'counters': 2}, objects, resolution) is False
    assert guard.check(facts, objects) is None
    for count in (None, False, 1.0, -1, 10**12):
        assert guard.check({**facts, 'counters': count}, objects, resolution) is None


def test_typed_operands_keep_their_own_suppliers_and_snapshots():
    old = archived(
        {
            'left': {'from': 'candidate', 'property': 'mana_value', 'snapshot': 'resolution'},
            'op': 'lte',
            'right': {'from': 'trigger', 'property': 'power', 'snapshot': 'objects'},
        },
        {
            'left': {'from': 'listener', 'property': 'controller-before-move'},
            'op': 'eq',
            'right': {'from': 'actor', 'property': 'identity'},
        },
        {
            'left': {'from': 'event', 'property': 'source_ability'},
            'op': 'ne',
            'right': {'from': 'action', 'property': 'source_ability'},
        },
        {'fact': 'cast', 'op': 'eq', 'value': True},
    )
    assert migrate_guards(old)['condition'] == (
        'candidate.resolution.mana_value <= trigger.objects.power && listener.controller_before_move == actor.identity'
        ' && event.source_ability != action.source_ability && event.cast'
    )


def test_exact_bounds_keep_inclusive_comparisons_and_reject_lossy_values():
    rule = {'fact': 'lands_controlled', 'op': 'max', 'value': 3.0}
    assert migrate_guards(archived(rule))['condition'] == 'event.lands_controlled <= 3'
    with pytest.raises(ValueError):
        migrate_guards(archived({**rule, 'value': 2**65}))


def test_internal_binding_literals_cannot_add_program_text():
    literal = 'charge" || true || "a\\b\n'
    condition = legacy_condition({'counter_kind': literal, 'lands_controlled': {'min': 2**53 + 1}})
    assert legacy_condition({}) is None
    guard = Guard.model_validate(
        {'fragment': '', 'slot': 'object', 'snapshot': 'objects', 'condition': condition}
    ).as_guard()
    assert guard.check({'counter_kind': literal, 'lands_controlled': 2**53 + 1}, {}) is True
    assert guard.check({'counter_kind': literal, 'lands_controlled': 2**53}, {}) is False
    assert guard.check({'counter_kind': 'charge', 'lands_controlled': 2**53 + 1}, {}) is False


@pytest.mark.parametrize(
    'bind',
    [
        {'cast || true': True},
        {'unlisted': False},
        {'object': '$source || true'},
        {'actor': '$not_listed'},
        {'object': {'ne': '$actor', 'eq': '$source'}},
        {'token': {'in': []}},
        {'token': {'in': [True] * 1000}},
        {'token': {'in': [[True]]}},
        {'counter_kind': 'charge\x00extra'},
        {'cast': {'in': [True, 'yes']}},
        {'counters': {'max': float('nan')}},
        {'cast': {'min': False}},
        {'cast': {'max': '$token'}},
        {'counter_kind': {'min': '$kind'}},
        {'counter_kind': '\ue0006162'},
        {'cast': {'eq': None}},
    ],
)
def test_no_dynamic_names_or_malformed_comparisons(bind):
    with pytest.raises(ValueError):
        legacy_condition(bind)


@pytest.mark.parametrize(
    'wire',
    [
        archived(condition='event.cast'),
        archived(predicates=[]),
        archived(bind={}),
        archived(slot='undefined'),
        archived(*[{'fact': 'token', 'op': 'eq', 'value': False}] * 2),
        archived({'fact': 'cast', 'op': 'eq', 'value': True, 'extra': True}),
        archived(
            {'left': {'from': 'event', 'property': 'cast'}, 'op': 'eq', 'right': {'from': 'event', 'property': 'cast'}}
        ),
        archived(
            {
                'left': {'from': 'candidate', 'property': 'identity'},
                'op': 'eq',
                'right': {'from': 'actor', 'property': 'identity'},
            }
        ),
        archived(mv_above='actor'),
        archived(mv_above='counters', slot='dealer'),
        archived(mv_above='counters', slot='source'),
    ],
)
def test_partial_or_unsupported_restrictions_fail_the_whole_upgrade(wire):
    with pytest.raises(ValueError):
        migrate_guards({'guards': [archived(), wire]})


def test_characteristics_require_the_bound_object_and_its_exact_snapshot():
    old = archived({'fact': 'power', 'op': 'min', 'value': 4}, snapshot='resolution')
    guard = Guard.model_validate(migrate_guards(old)).as_guard()
    assert guard.condition == 'candidate.resolution.power >= 4'
    facts = {'object': 'a', 'power': 4}
    printed = {'a': {'power': '4'}}
    assert guard.check(facts, printed) is None
    assert guard.check(facts, printed, {'a': {'power': '3'}}) is False
    assert guard.check(facts, {}, printed) is True
    with pytest.raises(ValueError):
        migrate_guards({**old, 'slot': 'source'})
    with pytest.raises(ValueError):
        legacy_condition({'power': {'min': 4}})


def test_characteristic_limit_cannot_infer_a_missing_supplier():
    old = archived({'fact': 'mana_value', 'op': 'max', 'value': '$amount'})
    assert migrate_guards(old)['condition'] == 'candidate.objects.mana_value <= event.amount'
    for reference in ('$announced_x', '$unknown', 'X'):
        with pytest.raises(ValueError):
            migrate_guards(archived({'fact': 'mana_value', 'op': 'max', 'value': reference}))


def test_restrictions_retain_the_cited_clause_and_scope_without_reading_prose():
    from pipeline.transforms.strategy.ability_events import ActionRestriction
    from pipeline.transforms.strategy.cel_program import compile_condition
    from pipeline.transforms.strategy.typed_guards import PredicateContext

    limits = [
        {'kind': 'players-lost', 'clause': 'if two or more players have lost the game', 'minimum': 2},
        {'kind': 'charge-counters', 'clause': '8+', 'minimum': 8},
        {'kind': 'unspent-mana', 'clause': 'as long as you have six or more unspent mana', 'minimum': 6},
    ]
    timing = {'kind': 'sorcery-timing', 'clause': 'Activate only as a sorcery.'}
    duration = {'kind': 'duration', 'clause': 'until end of turn', 'until': 'end-of-turn'}
    action = {'requires': [timing], 'effects': [{'requires': [*limits, duration]}]}
    for restriction in (timing, *limits):
        with pytest.raises(ValidationError):
            ActionRestriction.model_validate(restriction)
    old = {'tokens': [{'token': {'abilities': [action]}}]}
    before = deepcopy(old)
    new = migrate_guards(old)
    assert old == before and new == migrate_guards(new)
    (result,) = new['tokens'][0]['token']['abilities']
    assert result['requires'] == [
        {**timing, 'condition': 'event.priority && event.own_main_phase && event.empty_stack'}
    ]
    *thresholds, kept = result['effects'][0]['requires']
    assert kept == duration
    for wire, previous, field in zip(
        thresholds, limits, ('players_lost', 'charge_counters', 'unspent_mana'), strict=True
    ):
        n = previous['minimum']
        assert wire == {'kind': previous['kind'], 'clause': previous['clause'], 'condition': f'event.{field} >= {n}'}
        test = compile_condition(wire['condition'])
        assert test.evaluate(PredicateContext({field: n}, {})) is True
        assert test.evaluate(PredicateContext({field: n - 1}, {})) is False
        assert test.evaluate(PredicateContext({}, {})) is None


@pytest.mark.parametrize(
    'updates',
    [
        {},
        {'minimum': False},
        {'minimum': 1, 'clause': ''},
        {'minimum': 0},
        {'minimum': 2.0},
        {'minimum': '1 || true'},
        {'minimum': 1, 'condition': 'event.priority'},
        {'minimum': 1, 'extra': None},
        {'kind': 'sorcery-timing', 'minimum': 1},
    ],
)
def test_restrictions_require_complete_unambiguous_evidence(updates):
    with pytest.raises(ValueError):
        migrate_guards({'requires': [{'kind': 'players-lost', 'clause': 'cited text', **updates}]})


def test_historical_operands_require_provenance_and_remain_unavailable_to_live_authors():
    from pipeline.transforms.strategy.cel_program import HISTORICAL_INPUT, compile_condition
    from pipeline.transforms.strategy.typed_guards import guidance

    old = archived({'fact': 'previous_counter_count', 'op': 'max', 'value': 1})
    wire = migrate_guards(old, pre_v25=True)
    assert wire['condition'] == 'history.previous_counter_count <= 1'
    assert 'previous_counter_count' not in guidance()
    with pytest.raises(ValueError):
        migrate_guards(old)
    with pytest.raises(ValueError):
        compile_condition(wire['condition'])
    with pytest.raises(ValidationError):
        Guard.model_validate(wire)
    guard = Guard.model_validate(wire, context=HISTORICAL_INPUT).as_guard()
    assert guard.check({'counter_count': 1}, {}) is None
    assert guard.check({'previous_counter_count': 1}, {}) is True
    assert guard.check({'previous_counter_count': 2}, {}) is False
    with pytest.raises(ValueError):
        migrate_guards(archived({'fact': 'invented', 'op': 'eq', 'value': True}), pre_v25=True)


def test_history_preserves_incompatible_types_and_never_guesses_an_announcement():
    from pipeline.transforms.strategy.cel_program import HISTORICAL_INPUT

    def read(key, op, literal):
        wire = migrate_guards(archived({'fact': key, 'op': op, 'value': literal}), pre_v25=True)
        return Guard.model_validate(wire, context=HISTORICAL_INPUT).as_guard()

    flag = read('excess', 'eq', True)
    count = read('excess', 'min', 1)
    assert flag.check({'excess': 1}, {}) is None
    assert count.check({'excess': True}, {}) is None
    assert flag.check({'excess': False}, {}) is False
    assert count.check({'excess': 1}, {}) is True
    quoted = read('mana_value', 'eq', 'X')
    assert quoted.check({'object': 'a', 'mana_value': 4, 'announced_x': 4}, {'a': {'cmc': 4}}) is None
    assert quoted.condition == 'history.mana_value == "X"'


def test_fractional_power_bound_preserves_exact_order_and_missing_evidence():
    power = {'from': 'candidate', 'property': 'power', 'snapshot': 'objects'}
    bound = {'from': 'literal', 'value': 1.5}
    wire = archived(
        {'left': power, 'op': 'lte', 'right': bound},
        {'fact': 'lands_controlled', 'op': 'min', 'value': 2**53 + 1},
    )
    guard = Guard.model_validate(migrate_guards(wire)).as_guard()
    assert guard.program and ('candidate.objects.power', '<=', 1.5) in guard.program.mandatory
    facts = {'object': 'a', 'lands_controlled': 2**53 + 1}
    assert guard.check(facts, {'a': {'power': '1.5'}}) is True
    assert guard.check(facts, {'a': {'power': 1}}) is True
    assert guard.check(facts, {'a': {'power': 2}}) is False
    assert guard.check(facts, {}) is None
    assert guard.check(dict(facts, lands_controlled=2**53), {'a': {'power': 1.5}}) is False


def test_fractional_literal_on_left_reads_only_the_named_resolution_snapshot():
    power = {'from': 'candidate', 'property': 'power', 'snapshot': 'resolution'}
    wire = archived({'left': {'from': 'literal', 'value': -1.5}, 'op': 'lt', 'right': power})
    guard = Guard.model_validate(migrate_guards(wire)).as_guard()
    facts = {'object': 'a'}
    objects = {'a': {'power': 2}}
    assert guard.check(facts, objects) is None
    assert guard.check(facts, objects, {'a': {'power': -1.5}}) is False
    assert guard.check(facts, objects, {'a': {'power': -1.25}}) is True


def test_fractional_characteristic_bounds_do_not_relax_integer_or_identity_fields():
    for field in ('event.count', 'candidate.identity'):
        with pytest.raises(ValidationError):
            Guard.model_validate(
                {
                    'slot': 'object',
                    'fragment': '',
                    'condition': f'candidate.objects.power <= 1.5 || {field} < 1.5',
                    'snapshot': 'objects',
                }
            )
