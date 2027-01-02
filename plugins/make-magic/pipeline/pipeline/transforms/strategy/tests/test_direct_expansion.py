"""Apply the shared mechanical rules directly to graph evidence."""

from typing import assert_type

import pytest

from pipeline.transforms.strategy import corpus_actions, corpus_triggers, earthbend
from pipeline.transforms.strategy.card_rules import Endpoint
from pipeline.transforms.strategy.event_evidence import Ability
from pipeline.transforms.strategy.instructions import Effect
from pipeline.transforms.strategy.token_rules import Cost


def test_explore_keeps_the_selection_only_on_the_creature_and_its_counter():
    explorer = Ability(
        'Source',
        2,
        1,
        'explorer',
        'Target creature you control explores.',
        None,
        output=Endpoint(event='explore', subject='deck', actor='you', fragment=''),
        from_results=('choice',),
        action_id=(2, 1),
        result_index=1,
        conditions=('The target must be legal.',),
    )
    rows = assert_type(corpus_actions.expand(explorer), list[Ability])
    assert rows[0] is explorer
    assert [(r.output.event, r.from_results, corpus_actions.counter_kind(r)) for r in rows if r.output] == [
        ('explore', ('choice',), None),
        ('counter-placed', ('choice',), '+1/+1'),
        ('card-revealed', (), None),
        ('card-enters-graveyard', (), None),
    ]
    for row in rows[1:]:
        assert row.action_id == (2, 1) and row.result_index == 1
        assert len(row.conditions) == 2 and row.conditions[:1] == explorer.conditions


def test_ascend_binds_timing_to_each_face_without_changing_the_source():
    source = Ability(
        'Source',
        0,
        1,
        'blessing',
        'Ascend',
        None,
        keyword_rule='ascend',
        output=Endpoint(event='citys-blessing', subject='player', actor='you', fragment=''),
        conditions=('You control ten or more permanents.',),
    )
    spell = assert_type(corpus_triggers.bind_holder(source, {'type_line': 'Instant'}), Ability)
    permanent = corpus_triggers.bind_holder(source, {'type_line': 'Artifact'})
    assert spell.kind == 'spell' and spell.conditions == (*source.conditions, 'Check as this spell resolves.')
    assert permanent.kind is None and 'continuously' in permanent.conditions[-1]
    assert source.kind is None and source.conditions == ('You control ten or more permanents.',)


def test_evolve_requires_a_comparison_when_the_holder_has_variable_power():
    source = Ability(
        'Source',
        1,
        1,
        'counter',
        'Evolve',
        None,
        keyword_rule='evolve',
        trigger=Endpoint(event='creature-enters-battlefield', subject='other', actor='you', fragment=''),
        output=Endpoint(event='counter-placed', subject='self', actor='you', fragment=''),
    )
    card = {'power': '*', 'toughness': '2'}
    bound = corpus_triggers.bind_holder(source, card)
    assert bound.trigger and bound.trigger.guards[0].condition == 'event.greater_power_or_toughness'
    assert corpus_triggers.counter_kind(bound, card) == '+1/+1'
    fixed = corpus_triggers.bind_holder(source, card | {'power': '1'})
    assert fixed.trigger and fixed.trigger.fragment == 'pow>1 or tou>2' and not fixed.trigger.guards


def test_earthbend_keeps_one_paid_selection_for_both_conditional_returns():
    source = Ability(
        'Source',
        3,
        1,
        'land',
        '{T}: Earthbend X.',
        None,
        kind='activated',
        cost=Cost(tap=True),
        action_id=(3, 1),
        payment_id=(3, 1),
        output=earthbend.selector(),
        targets=True,
    )
    rows = assert_type(earthbend.expand(source), list[Ability])
    assert rows[0] is source
    assert [(r.output.event, r.output.origin, r.tapped) for r in rows[1:] if r.output] == [
        ('counter-placed', 'battlefield', None),
        ('recursion-from-graveyard', 'graveyard', True),
        ('permanent-enters-battlefield', 'exile', True),
    ]
    assert corpus_actions.counter_kind(rows[1]) == '+1/+1'
    for result in rows[1:]:
        assert result.from_results == ('land',) and result.evidence == source.evidence
        assert result.action_id == result.payment_id == (3, 1) and result.cost == source.cost
        assert isinstance(result.conditions, tuple) and len(result.conditions) == 1


def test_earthbend_checks_the_quoted_price_and_every_command_without_an_action():
    marker = Effect(earthbend=True, output=None)
    clause = '{T}: Earthbend 1, then earthbend X.'
    lines = [f'Lands you control have "{clause}"']
    price = Cost(tap=True)
    earthbend.validate_effects(1, 'activated', price, [marker, marker], lines, source_clause=clause)
    with pytest.raises(ValueError, match='activation price'):
        earthbend.validate_effects(1, 'activated', None, [marker, marker], lines, source_clause=clause)
    with pytest.raises(ValueError, match='each printed command'):
        earthbend.validate_effects(1, 'activated', price, [marker], lines, source_clause=clause)


def test_earthbend_requires_its_printed_trigger_or_schedule():
    effects = [Effect(earthbend=True, output=None)]
    lines = ['When this creature enters, earthbend 2.']
    trigger = Endpoint(event='creature-enters-battlefield', subject='self', actor='you', fragment='')
    earthbend.validate_effects(1, 'triggered', None, effects, lines, trigger=trigger)
    with pytest.raises(ValueError, match='printed trigger'):
        earthbend.validate_effects(1, 'triggered', None, effects, lines)
    schedule = 'At the beginning of your end step'
    lines = [f'{schedule}, earthbend 2.']
    earthbend.validate_effects(1, 'triggered', None, effects, lines, conditions=[schedule])
    with pytest.raises(ValueError, match='printed schedule'):
        earthbend.validate_effects(1, 'triggered', None, effects, lines)


def test_earthbend_cannot_use_the_last_line_as_a_zero_numbered_citation():
    effects = [Effect(earthbend=True, output=None)]
    with pytest.raises(ValueError, match='own source line'):
        earthbend.validate_effects(0, 'spell', None, effects, ['Earthbend 2.'])
