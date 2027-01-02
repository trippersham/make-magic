"""A required payment operation has its own position and operands on the author wire."""

import json

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy import ability_migration
from pipeline.transforms.strategy.casting_costs import mana_symbols
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.structured_author import GenerationError, checked_document
from pipeline.transforms.strategy.tests.test_ability_compiler import ACT, DRAW, EMPTY, OBJ, RESULT, ref
from pipeline.transforms.strategy.token_rules import Cost as Price

BASE = {'mana': None, 'events': [], 'loyalty': None, **({} if CANONICAL else {'crew_power': None}), 'additional': None}
PUT = {'event': 'counter-placed', 'subject': ref('self'), 'counter_kind': '-1/-1', 'quantity': 1}
TAP = {'event': 'became-tapped', 'subject': ref('self'), 'symbol': '{T}'}
UNTAP = dict(RESULT, event='untap', subject=ref('self'))
SCHEMA = ac.Extraction.model_json_schema()
NEW_PRICE_FIELDS = {'put_counter', 'put_count', 'remove_count', 'tap_count', 'return_count', 'remove_from'}


def document(cost):
    return dict(EMPTY, abilities=[dict(ACT, cost=cost, effects=[UNTAP])])


def test_cost_provider_requires_native_declarations_and_roundtrips_self_placement():
    old = document(Price(tap=True).model_dump(exclude=NEW_PRICE_FIELDS))
    with pytest.raises(ValidationError):
        ac.Extraction.model_validate_json(json.dumps(old))
    with pytest.raises(GenerationError):
        checked_document(json.dumps(old).encode(), SCHEMA)
    wire = document(dict(BASE, events=[PUT]))
    raw = checked_document(json.dumps(wire).encode(), SCHEMA)
    parsed = ac.Extraction.model_validate_json(raw)
    assert parsed.model_dump(mode='json') == wire
    activation = parsed.abilities[0]
    assert isinstance(activation, ac.ActivatedAbility)
    assert activation.cost.events[0].event == 'counter-placed'
    assert activation.effects[0].model_dump() == UNTAP
    assert activation.cost.as_cost().model_dump(exclude_defaults=True) == {'put_counter': '-1/-1', 'put_count': 1}


def test_cost_archive_tap_and_selected_sacrifice_stay_on_the_same_action():
    price = Price(tap=True, mana='{2}', sacrifice='', sacrifice_token=True, sacrifice_count=3)
    legacy = document(price.model_dump(exclude=NEW_PRICE_FIELDS))
    migrated = ability_migration.migrate_costs(legacy)
    assert legacy == document(price.model_dump(exclude=NEW_PRICE_FIELDS))
    sacrifice = {
        'event': 'permanent-sacrificed',
        'subject': dict(OBJ, zone='battlefield', controller='you', token=True),
        'quantity': 3,
    }
    assert migrated == document(dict(BASE, mana='{2}', events=[TAP, sacrifice]))
    wire = checked_document(json.dumps(migrated).encode(), SCHEMA)
    assert ac.Extraction.model_validate_json(wire) == ac.Extraction.model_validate(legacy)
    assert ac.Cost.model_validate(migrated['abilities'][0]['cost']).as_cost() == price


@pytest.mark.parametrize('quantity', [False, True, 0, -2, '1', 1.5, None])
def test_counter_cost_needs_an_exact_positive_number(quantity):
    bad = dict(BASE, events=[dict(PUT, quantity=quantity)])
    with pytest.raises(GenerationError):
        checked_document(json.dumps(document(bad)).encode(), SCHEMA)
    with pytest.raises(ValidationError):
        ac.Cost.model_validate(bad)


@pytest.mark.parametrize(
    'bad',
    [
        dict(PUT, subject=ref('you')),
        dict(PUT, subject=ref('self', via='equipped')),
        dict(PUT, subject=ref('self', role='source')),
        dict(PUT, counter_kind=''),
        dict(PUT, counter_kind=' '),
        dict(PUT, counter_kind=None),
        dict(PUT, event='counter-modified'),
        dict(PUT, optional=True),
        dict(TAP, symbol=None),
        dict(TAP, symbol='{Q}'),
        dict(TAP, subject=dict(OBJ, controller='you', zone='battlefield')),
        dict(TAP, quantity=1),
        dict(DRAW, quantity=1),
    ],
)
def test_provider_and_model_reject_wrong_cost_roles_and_mixed_operands(bad):
    cost = dict(BASE, events=[bad])
    with pytest.raises(GenerationError):
        checked_document(json.dumps(document(cost)).encode(), SCHEMA)
    with pytest.raises(ValidationError):
        ac.Cost.model_validate(cost)


@pytest.mark.parametrize(
    'fields',
    [
        {'mana': '{2}{W/P}', 'tap': True, 'tap_permanent': 't:creature'},
        {'loyalty': 0},
        {'loyalty': -2},
        {'crew_power': 0},
        {'sacrifice_self': True, 'sacrifice': 't:food', 'sacrifice_token': False, 'sacrifice_count': 2},
        {'exile_self_from_hand': True, 'exile_from_graveyard': '', 'exile_count': 1},
        {'exile_self_from_graveyard': True, 'exile_from_hand': 'c:u', 'exile_count': 2},
        {'exile_from_hand': '', 'exile_from_graveyard': 't:creature'},
        {'discard': True},
        {'discard': 1},
        {'discard': 3, 'life': 2},
        {'unattach': 't:equipment', 'return_permanent': 't:land', 'remove_counter': 'charge'},
        {'additional': {'life': 'X', 'effect': {'line': 2, 'modifier': '-X/-X', 'fragment': 't:creature'}}},
        {'additional': {'sacrifice': 't:creature', 'count': 'X', 'effect': {'line': 2, 'targets': 'X'}}},
        {'additional': {'one_of': {'life': 5, 'mana': '{2}'}}},
        {
            'additional': {
                'exile_from_hand': 'c:w',
                'count': 'N',
                'reduce_generic_each': 2,
                'effect': {'line': 2, 'max_mana_value': 'X'},
            }
        },
    ],
)
def test_complete_price_preserves_every_operand_through_provider_and_projection(fields):
    price = Price.model_validate(fields)
    cost = ac.Cost.model_validate(price.model_dump(exclude=NEW_PRICE_FIELDS))
    wire = checked_document(cost.model_dump_json().encode(), ac.Cost.model_json_schema())
    assert ac.Cost.model_validate_json(wire) == cost
    assert set(json.loads(wire)) == set(BASE)
    assert cost.as_cost().model_dump(exclude_defaults=True) == fields
    assert type(cost.as_cost().discard) is type(price.discard)


def test_cost_adapter_rejects_partial_or_ambiguous_shapes_and_contradictions():
    old = Price(tap=True).model_dump()
    for bad in (
        {'tap': True},
        {k: v for k, v in old.items() if k != 'life'},
        dict(old, events=[]),
        dict(old, tap=1),
        dict(old, discard='1'),
        dict(old, exile_count=2),
        dict(BASE, events=[TAP], tap=True),
        dict(BASE, events=[TAP, TAP]),
        dict(BASE, mana='{T}'),
        dict(BASE, mana='{1}{Q}'),
        dict(BASE, mana='{1}{UNKNOWN}'),
        dict(BASE, mana='{1}', additional={'one_of': {'life': 5, 'mana': '{2}'}}),
        BASE,
    ):
        with pytest.raises(ValidationError):
            ac.Cost.model_validate(bad)
        with pytest.raises(ValidationError):
            ability_migration.migrate_costs(document(bad))


def test_payment_order_uses_authored_occurrences_including_both_taps_and_explicit_counts():
    artifact = dict(OBJ, zone='battlefield', controller='you', fragment='t:artifact')
    events = [
        {'event': 'life-loss-drain', 'subject': ref('you'), 'quantity': 2},
        TAP,
        PUT,
        dict(TAP, subject=artifact, symbol=None, quantity=2),
        {'event': 'permanent-returned', 'subject': artifact, 'quantity': 1},
        dict(PUT, event='counter-removed', counter_kind='charge', quantity=3),
    ]
    price = ac.Cost.model_validate(dict(BASE, mana='{R}', events=events))
    assert price.payment_order() == (
        'life',
        'tap',
        'put_counter',
        'tap_permanent',
        'return_permanent',
        'remove_counter',
    )
    assert price.as_cost().model_dump(exclude_defaults=True) == {
        'mana': '{R}',
        'life': 2,
        'tap': True,
        'put_counter': '-1/-1',
        'put_count': 1,
        'tap_permanent': 't:artifact',
        'tap_count': 2,
        'return_permanent': 't:artifact',
        'return_count': 1,
        'remove_counter': 'charge',
        'remove_count': 3,
    }
    assert ac.Cost.model_validate_json(price.model_dump_json()).payment_order() == price.payment_order()
    assert ac.Cost.model_validate(dict(BASE, loyalty=0)).payment_order() == ()


def test_archived_energy_symbol_survives_replay_without_authorizing_mana():
    archived = Price(mana='{E}').model_dump(exclude=NEW_PRICE_FIELDS)
    cost = ac.Cost.model_validate(archived)
    assert cost.mana == '{E}' and not cost.events
    with pytest.raises(ValueError):
        mana_symbols(cost.mana)


def test_cost_schema_examples_roundtrip_and_fingerprint_survives_a_new_process():
    """Provider references must stay stable across launches for warm cache admission."""
    import subprocess
    import sys

    schema = ac.Cost.model_json_schema()
    assert schema['examples'] and set(schema['required']) == set(BASE)
    for example in schema['examples']:
        raw = checked_document(json.dumps(example).encode(), schema)
        assert ac.Cost.model_validate_json(raw).model_dump(mode='json') == example
    fresh = subprocess.check_output(
        [
            sys.executable,
            '-B',
            '-c',
            'import json; from pipeline.transforms.strategy.ability_contract import Cost; '
            'print(json.dumps(Cost.model_json_schema()))',
        ]
    )
    assert fresh.decode().strip() == json.dumps(schema)
