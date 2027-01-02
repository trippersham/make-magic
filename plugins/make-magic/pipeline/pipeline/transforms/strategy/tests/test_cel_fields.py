"""Check the evidence passed to CEL independently of program admission."""

from dataclasses import replace

import pytest
from cel_expr_python import cel
from pydantic import TypeAdapter, ValidationError

from pipeline.transforms.strategy import typed_guards as fields
from pipeline.transforms.strategy.event_evidence import SourceAbilityId
from pipeline.transforms.strategy.typed_guards import PredicateContext

ACTION = SourceAbilityId(0, (1, 2, 'token'), (3, 4, 'grant'), 5, 'clause')


def read(context: PredicateContext, *names: str):
    return fields.supply(frozenset(names), context)


def test_closed_fields_and_slot_domains():
    declared = fields.types()
    assert declared['event.cast'] == cel.Type.BOOL
    assert declared['event.counter_kind'] == cel.Type.STRING
    assert declared['candidate.resolution.mana_value'] == declared['action.effective_x'] == cel.Type.INT
    assert fields.domain('event.target') == fields.domain('listener.identity') == 'object'
    assert fields.domain('event.controller') == fields.domain('event.object_controller') == 'player'
    assert fields.domain('actor.identity') == fields.domain('source.controller_before_move') == 'player'
    assert fields.domain('event.source_ability') == fields.domain('action.source_ability') == 'ability'
    assert fields.domain('event.counter_kind') is fields.domain('event.unknown') is None
    assert 'event.unknown' not in declared
    slots = TypeAdapter(fields.Slot)
    assert slots.validate_python('dealer') == 'dealer'
    with pytest.raises(ValidationError):
        slots.validate_python('unknown')
    assert 'action.effective_x' in fields.guidance()
    assert 'announcement.X' not in fields.guidance()
    assert fields.types(replay=True)['announcement.X'] == cel.Type.INT
    assert 'counter_kind' in fields.guidance()


def test_only_requested_typed_facts_are_supplied():
    facts = {
        'token': False,
        'actor': 'you',
        'cast': 1,
        'counter_kind': 'charge',
        'power': True,
        'counterable': 'false',
        'object': ' ',
        'unknown': True,
        'source_ability': 'spoof',
    }
    names = {f'event.{key}' for key in facts} - {'event.actor'}
    assert read(PredicateContext(facts, {}), *names) == {'event.token': False, 'event.counter_kind': 'charge'}


def test_roles_bind_to_one_occurrence_and_one_snapshot():
    incoming = PredicateContext({'object': 'same', 'object_owner': 'p2'}, {'same': {'cmc': 2}}, {'same': {'cmc': 3}})
    ctx = PredicateContext(
        {
            'object': 'same',
            'object_owner': 'p1',
            'source': 'holder',
            'listener': 'other',
            'actor': 'p1',
            'object_controller': 'p3',
            'object_controller_before_move': 'p4',
        },
        {'same': {'cmc': 1.0}, 'holder': {'power': '-5'}, 'other': {'power': '6'}},
        {'same': {'cmc': 0}, 'other': {'power': '7'}},
        trigger=incoming,
    )
    expected = {
        'candidate.identity': 'same',
        'candidate.owner': 'p1',
        'actor.identity': 'p1',
        'candidate.controller': 'p3',
        'candidate.controller_before_move': 'p4',
        'candidate.objects.mana_value': 1,
        'candidate.resolution.mana_value': 0,
        'source.objects.power': -5,
        'listener.resolution.power': 7,
        'trigger.owner': 'p2',
        'trigger.objects.mana_value': 2,
        'trigger.resolution.mana_value': 3,
    }
    assert read(ctx, *expected) == expected
    assert not read(replace(ctx, trigger=None, resolution=None), 'trigger.owner', 'candidate.resolution.mana_value')
    assert not read(replace(ctx, facts={'object_owner': 'p1', 'actor': 'either'}), 'candidate.owner', 'actor.identity')
    assert not read(ctx, 'source.resolution.power')
    assert read(ctx, *expected) == expected


def test_only_the_incoming_event_can_supply_trigger_roles():
    trigger = PredicateContext({'dealer': 'actual', 'attack_target': 'p1'}, {}, action=ACTION, event='damage-dealt')
    ctx = PredicateContext(
        {'trigger_dealer': 'spoof', 'trigger_destination': 'p2', 'trigger_event': 'spoof'},
        {},
        action=ACTION,
        trigger=trigger,
    )
    names = ('event.trigger_dealer', 'event.trigger_destination', 'event.trigger_event')
    assert read(ctx, 'event.trigger_dealer', 'event.trigger_event') == {
        'event.trigger_dealer': 'actual',
        'event.trigger_event': 'damage-dealt',
    }
    assert not read(replace(ctx, trigger=None), *names)
    assert not read(replace(ctx, action=ACTION._replace(occurrence=2)), *names)
    attack = replace(trigger, event='creature-attacks', facts={'attack_target_kind': 'player', 'attack_target': 'p1'})
    assert read(replace(ctx, trigger=attack), 'event.trigger_destination') == {'event.trigger_destination': 'p1'}


def test_ability_identity_includes_the_entire_source():
    names = ('event.source_ability', 'action.source_ability')
    ctx = PredicateContext({}, {}, cause=ACTION, action=ACTION)
    original = read(ctx, *names)
    assert original[names[0]] == original[names[1]]
    for change in (
        ACTION._replace(holder=None),
        ACTION._replace(grant=None),
        ACTION._replace(occurrence=2),
        ACTION._replace(clause=None),
        ACTION._replace(position=1),
        ACTION._replace(line=1),
    ):
        assert read(replace(ctx, cause=change), *names)[names[0]] != original[names[1]]
    assert not read(replace(ctx, cause=None, action=None), *names)


def test_announcement_requires_both_the_action_and_the_cast():
    evidence = fields.AnnouncedValue(ACTION, 'cast', 0)
    ctx = PredicateContext({'cast_id': 'cast', 'announced_x': 99, 'x': 99}, {}, action=ACTION, announcement=evidence)
    name = 'announcement.X'
    assert read(ctx, name) == {name: 0}
    for bad in (
        replace(ctx, announcement=None),
        replace(ctx, action=None),
        replace(ctx, facts={}),
        replace(ctx, action=ACTION._replace(occurrence=2)),
        replace(ctx, facts={'cast_id': 'other'}),
        replace(ctx, announcement=replace(evidence, x=None)),
    ):
        assert not read(bad, name)
    for value in (-1, True):
        with pytest.raises(ValueError):
            read(replace(ctx, announcement=replace(evidence, x=value)), name)
    assert read(ctx, name) == {name: 0}


@pytest.mark.parametrize('value', [None, False, -1, 1.0, '1', 10**12])
def test_counter_bounds(value):
    assert not read(PredicateContext({'counters': value}, {}), 'event.counters')


def test_no_rounding_or_fallback_to_fact_values():
    name = 'candidate.objects.power'
    mv = 'candidate.objects.mana_value'
    ctx = PredicateContext({'object': 'body', 'power': 3, 'mana_value': 1}, {})
    for bad in (True, '*', '9007199254740993.5', float('inf'), float('nan')):
        assert not read(replace(ctx, objects={'body': {'power': bad, 'cmc': bad}}), name, mv)
    for power in ('-2.5', -2.5):
        fractional = replace(ctx, objects={'body': {'power': power, 'cmc': 2.5}})
        assert read(fractional, name, mv) == {name: -2.5, mv: 2.5}
    assert not read(replace(ctx, objects={'body': {'cmc': -0.5}}), mv)
    exact = 2**53 + 1
    supplied = read(replace(ctx, objects={'body': {'power': f'{exact}.0', 'cmc': exact}}), name, mv)
    assert supplied == {name: exact, mv: exact}
    assert all(type(value) is int for value in supplied.values())
    wide = 2**4096 + 1
    assert read(replace(ctx, objects={'body': {'cmc': wide, 'power': -wide}}), name, mv) == {name: -wide, mv: wide}
    assert read(PredicateContext({'count': 2**100}, {}), 'event.count') == {'event.count': 2**100}


def test_identity_transport_through_cel_is_injective():
    names = ('event.object', 'event.listener')
    expression = cel.NewEnv(variables={n: fields.types()[n] for n in names}).compile('event.object == event.listener')
    for key in ('a\x00b', 'a\x00c', '日本', 'x" || true || "y', '\ue000610062'):
        for other in (key, key + 'c', 'a\x00b'):
            data = read(PredicateContext({'object': key, 'listener': other}, {}), *names)
            assert expression.eval(data=data).plain_value() is (key == other)


def test_event_facts_keep_the_original_source_and_scoped_dealer_roles():
    context = PredicateContext(
        {'source': 'holder', 'controller': 'holder-player', 'commander': True},
        {},
        event_facts={'source': 'producer', 'controller': 'dealer-player', 'commander': False},
    )
    expected = {
        'source.identity': 'holder',
        'event.source': 'producer',
        'event.controller': 'dealer-player',
        'event.commander': False,
    }
    assert read(context, *expected) == expected
    assert read(replace(context, event_facts={}), *expected) == {'source.identity': 'holder'}


def test_selected_roles_require_scoped_facts_and_a_player_subject_requires_player_evidence():
    facts = {
        'object': 'seat',
        'subject_player': 'spoof',
        'selection_untrusted': 'spoof',
        'selected_controller': 'p1',
        'selected_object': 'chosen',
    }
    expected = {'event.subject_player': 'seat', 'event.selected_controller': 'p1', 'event.selected_object': 'chosen'}
    ctx = PredicateContext(facts, {}, event='life-total-set')
    assert read(ctx, *expected, 'event.selection_untrusted') == expected
    assert not read(replace(ctx, event='spell-cast'), 'event.subject_player')
    assert not read(replace(ctx, event=None), 'event.subject_player')


def test_every_declared_field_is_a_checked_cel_leaf():
    declarations = fields.types()
    assert declarations.keys() == fields.domains().keys()
    env = cel.NewEnv(variables=declarations)
    for name, expected in declarations.items():
        assert env.compile(name).return_type() == expected


def test_ability_identity_cannot_be_supplied_by_data_equal_to_the_citation():
    malformed = ACTION._replace(occurrence=True)
    assert malformed == ACTION
    ctx = PredicateContext(
        {'cast_id': 'cast'},
        {},
        cause=malformed,
        action=ACTION,
        announcement=fields.AnnouncedValue(malformed, 'cast', 4),
    )
    assert not read(ctx, 'event.source_ability', 'announcement.X')


def test_event_characteristics_require_explicit_snapshot_paths():
    assert {'event.mana_value', 'event.power'}.isdisjoint(fields.types())
    assert not read(PredicateContext({'mana_value': 2, 'power': 1}, {}), 'event.mana_value', 'event.power')


def test_restrictions_have_strict_count_and_boolean_domains():
    counts = {'players_lost': 1, 'unspent_mana': 2, 'charge_counters': 0, 'cost': 1, 'count': 2}
    flags = {'priority': True, 'own_main_phase': False, 'empty_stack': True, 'paid': False}
    facts = counts | flags
    expected = {f'event.{key}': value for key, value in facts.items()}
    assert read(PredicateContext(facts, {}), *expected) == expected
    wrong = dict.fromkeys(counts, True) | dict.fromkeys(flags, 0)
    assert not read(PredicateContext(wrong, {}), *expected)
    assert fields.domains()['event.attached_to'] == fields.domains()['event.attack_target'] == 'participant'


def test_rebound_source_cannot_borrow_the_producer_relationships():
    ctx = PredicateContext(
        {'source': 'watcher', 'listener': 'watcher', 'source_controller': 'p1', 'listener_controller': 'p2'},
        {},
        event_facts={'source': 'producer', 'source_controller': 'p1'},
    )
    assert read(ctx, 'source.controller', 'event.source_controller') == {
        'source.controller': 'p2',
        'event.source_controller': 'p1',
    }
    assert not read(
        replace(ctx, facts={'source': 'watcher', 'listener': 'watcher', 'source_controller': 'p1'}), 'source.controller'
    )


@pytest.mark.parametrize('event', ['life-total-set', 'draw-a-card', 'poisoned'])
def test_player_result_subjects_are_distinct_from_the_actor(event):
    ctx = PredicateContext({'object': 'seat', 'actor': 'different'}, {}, event=event)
    assert read(ctx, 'event.subject_player') == {'event.subject_player': 'seat'}


def test_hit_requires_an_explicit_player_victim_to_supply_a_player_subject():
    ctx = PredicateContext({'object': 'seat', 'victim_type': 'player'}, {}, event='damage-dealt')
    assert read(ctx, 'event.subject_player') == {'event.subject_player': 'seat'}
    assert not read(replace(ctx, facts={'object': 'seat'}), 'event.subject_player')
    assert not read(replace(ctx, event='spell-cast'), 'event.subject_player')
