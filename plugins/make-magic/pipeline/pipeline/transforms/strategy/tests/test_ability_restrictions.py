"""Check authored CEL restrictions against the source and both sides of a payment."""

import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import card_extraction as author
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_author import SOURCE
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, TRIGGER, archived_packet, card
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_restrictions import LIMIT, LOSSES, TIMING, activation, facts


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def test_restriction_examples_round_trip_as_authored_cel():
    schema = ac.Extraction.model_json_schema()
    assert 'Threshold' not in schema['$defs']
    shape = schema['$defs']['ActionRestriction']
    assert list(shape['properties']) == shape['required'] == ['kind', 'clause', 'condition']
    assert all(prop['description'] for prop in shape['properties'].values())
    validator = Draft202012Validator(schema).evolve(schema=shape)
    prompt = author.ability_prompt(author.card_input(SOURCE))
    assert {item['kind'] for item in shape['examples']} == {
        'sorcery-timing',
        'players-lost',
        'unspent-mana',
        'charge-counters',
        *(['own-turn', 'opponent-turn', 'actor-off-turn', 'trigger-limit'] if CANONICAL else []),
    }
    for example in shape['examples']:
        validator.validate(example)
        rule = ev.ActionRestriction.model_validate(example)
        assert rule.model_dump() == example
        assert rule.model_dump_json() in prompt
    for bad in (
        {'kind': 'sorcery-timing', 'clause': TIMING},
        {'kind': 'players-lost', 'clause': LOSSES, 'minimum': 3},
        dict(LIMIT, condition=None),
        dict(LIMIT, minimum=1),
    ):
        assert not validator.is_valid(bad)
        with pytest.raises(ValidationError):
            ev.Evidence.model_validate({'conditions': [], 'requires': [bad]})
    for condition in ('event.players_lost', 'event.unknown', 'event.empty_stack &&'):
        with pytest.raises(ValidationError):
            ev.ActionRestriction.model_validate(dict(LIMIT, condition=condition))


def test_sorcery_condition_must_prove_the_entire_window_for_payment_and_draw():
    for program in (
        'event.priority && event.own_main_phase',
        'event.priority && event.own_main_phase || event.empty_stack',
        LIMIT['condition'] + ' || event.cast',
        LIMIT['condition'] + ' && event.cast',
    ):
        graph = activation(dict(LIMIT, condition=program))
        assert graph.gaps and not graph.payments and not graph.select(Selector(0, 'draw-a-card'))
    reordered = 'event.empty_stack && (event.priority && event.own_main_phase)'
    graph = activation(dict(LIMIT, condition=reordered))
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    (paid,) = graph.payments
    for edge in draw, paid:
        (rule,) = edge.restrictions
        assert isinstance(rule, ev.ActionRestriction) and rule.condition == reordered
        assert graph.check_restrictions(edge, facts(edge, empty_stack=False)).possible is False
        assert graph.check_restrictions(edge, facts(edge, empty_stack=True)).possible is None


def test_intervening_condition_cannot_read_another_supplier():
    source = card('Clock', 'Artifact', f'At the beginning of your end step, {LOSSES}, draw a card.')
    ability = dict(TRIGGER, triggers=[{'step': 'end-step', 'player': 'you'}], conditions=[LOSSES], effects=[DRAW])

    def build(condition):
        rule = {'kind': 'players-lost', 'clause': LOSSES, 'condition': condition}
        return deck((source, archived_packet(dict(ability, requires=[rule]))))

    printed = 'event.players_lost >= 3'
    if CANONICAL:
        with pytest.raises(ValidationError, match='charge_counters'):
            build('event.charge_counters >= 3')
    for condition in (
        'holder.counters["charge"] >= 3' if CANONICAL else 'event.charge_counters >= 3',
        'event.unspent_mana > 3',
        printed + ' || event.cast',
        f'({printed} && event.cast) || ({printed} && !event.cast)',
    ):
        graph = build(condition)
        assert graph.gaps and not graph.select(Selector(0, 'draw-a-card'))
    narrowed = build('event.players_lost > 3')
    (late,) = narrowed.select(Selector(0, 'draw-a-card'))
    boundary = facts(late, lost_at_trigger=3, lost_at_resolution=3)
    assert narrowed.check_restrictions(late, boundary).possible is False
    graph = build(printed)
    (edge,) = graph.select(Selector(0, 'draw-a-card'))
    for first, second, expected in ((None, 2, False), (3, None, None), (3, 3, True)):
        evidence = facts(edge, lost_at_trigger=first, lost_at_resolution=second)
        assert graph.check_restrictions(edge, evidence).possible is expected
    with pytest.raises(ValueError, match='nonnegative'):
        graph.check_restrictions(edge, facts(edge, lost_at_trigger=True, lost_at_resolution=3))


def test_sorcery_evidence_keeps_numeric_values_out_of_flags_and_identity():
    graph = activation(LIMIT)
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    valid = {'priority': 'p', 'main_phase': True, 'turn_player': 'p', 'empty_stack': True}
    assert graph.check_restrictions(draw, facts(draw, **valid)).possible is True
    for bad in (
        {'main_phase': 1},
        {'empty_stack': 1},
        {'priority': 1, 'controller': 1, 'turn_player': 1},
    ):
        evidence = facts(draw, **(valid | bad))
        assert graph.check_restrictions(draw, evidence).possible is None
    assert graph.check_restrictions(draw, facts(draw, **valid)).possible is True
