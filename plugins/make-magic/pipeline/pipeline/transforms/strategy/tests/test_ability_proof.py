"""Check direct ability evidence against the same printed boundaries as the reader."""

import pytest

from pipeline.transforms.strategy.ability_proof import activation_source, payment_events, validate_effects
from pipeline.transforms.strategy.bindings import Guard
from pipeline.transforms.strategy.card_rules import (
    Endpoint,
    PaymentBindings,
    RedirectToSource,
    RequiredEvent,
    StackResponse,
)
from pipeline.transforms.strategy.instructions import Action, Effect
from pipeline.transforms.strategy.token_rules import Cost

DRAW = Effect(output=Endpoint(event='draw-a-card', subject='player', actor='you', fragment=''))


def test_grant_needs_a_distinct_price_unless_explicit():
    clause = '{0}: Draw a card.'
    text = f'Front | {{1}}: This creature gains "{clause}" until end of turn.'
    cost = Cost(mana='{0}')
    assert activation_source(1, None, cost, [text]) == clause
    ambiguous = text.replace('{1}', '{0}')
    assert activation_source(1, None, cost, [ambiguous]) is None
    assert activation_source(1, clause, cost, [ambiguous]) == clause
    assert activation_source(2, clause, cost, [text]) is None
    with pytest.raises(ValueError, match='own price'):
        activation_source(1, clause, Cost(mana='{1}'), [text])


def test_bound_payment_keeps_the_holder_and_event_order():
    cost = Cost(tap=True, remove_counter='charge', return_permanent='t:artifact')
    bindings = PaymentBindings(counter_on_self=True, returned='self')
    ports = payment_events(cost, bindings=bindings)
    assert [(p.event, p.subject, p.origin, p.fragment) for p in ports] == [
        ('became-tapped', 'self', None, ''),
        ('counter-removed', 'self', 'battlefield', ''),
        ('permanent-returned', 'self', 'battlefield', 't:artifact'),
    ]
    assert Action(line=1, kind='activated', cost=cost, effects=[DRAW]).payments(bindings=bindings) == ports
    assert payment_events(Cost(discard=True), 'cycling')[0].subject == 'self'
    assert payment_events(Cost(discard=True))[0].subject == 'deck'


def test_sacrifice_preserves_the_supplied_guards_without_mutating_them():
    cost = Cost(sacrifice='t:creature', sacrifice_self=True)
    guard = Guard(condition='event.controller == "you"')
    guards = [guard]
    own, other = payment_events(cost, sacrifice_token=False, sacrifice_guards=guards)
    assert own.subject == 'self' and other.subject == 'deck' and other.token is False
    assert other.guards == [guard, Guard(condition='event.object != event.source')]
    assert guards == [guard]
    assert payment_events(None) == []
    with pytest.raises(ValueError, match='selected sacrifice'):
        payment_events(None, sacrifice_token=False)


def test_symbolic_payment_requires_cast_evidence():
    cost = Cost.model_validate({'additional': {'one_of': {'life': 5, 'mana': '{2}'}}})
    with pytest.raises(ValueError, match='belongs to a cast'):
        payment_events(cost)
    cast = Action(line=1, kind='spell', casting='additional', cost=cost, effects=[Effect(line=2, output=None)])
    assert cast.payments() == [Endpoint(event='life-loss-drain', subject='player', actor='you', fragment='')]
    with pytest.raises(ValueError, match='selected sacrifice'):
        cast.model_copy(update={'sacrifice_token': False}).payments()


def test_targeting_alone_needs_no_selection_but_an_explicit_count_or_player_does():
    base = {'line': 1, 'kind': 'spell', 'targets': True, 'single_target': None}
    validate_effects(base, [DRAW], [])
    with pytest.raises(ValueError, match='printed selection'):
        validate_effects(dict(base, single_target=False), [DRAW], ['Draw a card.'])
    with pytest.raises(ValueError, match='player target'):
        validate_effects(dict(base, target_player='opponent'), [DRAW], ['Tap target land. Draw a card.'])
    validate_effects(dict(base, target_player='opponent'), [DRAW], ['Target opponent draws a card.'])


def test_shared_requirement_keeps_the_schedule_and_local_requirement_uses_its_own_line():
    clause = 'if you gained life this turn'
    required = RequiredEvent(
        endpoint=Endpoint(event='lifegain', subject='player', actor='you', fragment=''),
        window='this-turn',
        clause=clause,
    )
    schedule = 'At the beginning of each end step'
    base = {'line': 1, 'kind': 'triggered', 'conditions': [schedule, clause], 'requires': required}
    lines = [f'{schedule}, {clause}, draw a card.']
    validate_effects(base, [DRAW], lines)
    with pytest.raises(ValueError, match='printed schedule'):
        validate_effects(dict(base, conditions=[clause]), [DRAW], lines)

    local = DRAW.model_copy(update={'line': 2, 'conditions': [clause], 'requires': required})
    spell = {'line': 1, 'kind': 'spell'}
    validate_effects(spell, [local], ['Choose one —', f'• Draw a card {clause}.'])
    with pytest.raises(ValueError, match='own scope'):
        validate_effects(spell, [local], [f'Draw a card {clause}.', 'Draw a card.'])


def test_response_checks_the_price_and_the_complete_command_even_without_target_details():
    clause = 'Change a target of target spell or ability to this creature.'
    rule = RedirectToSource(operation='change', kind='either', clause=clause)
    response = Effect(response=rule, output=rule.target())
    base = {'line': 1, 'kind': 'activated', 'cost': Cost(mana='{U/P}')}
    validate_effects(base, [DRAW, response], ['{U/P}: ' + clause])
    with pytest.raises(ValueError, match='activation price'):
        validate_effects(base, [DRAW, response], ['{U}: ' + clause])
    with pytest.raises(ValueError, match='complete response'):
        validate_effects(base, [DRAW, response], ['{U/P}: ' + clause + ' Draw a card.'])


def test_response_cannot_borrow_a_sibling_permanent_selection():
    clause = 'You may choose new targets for target spell or ability.'
    base = {'line': 1, 'kind': 'spell', 'targets': True, 'single_target': True}
    response = Effect(output=None, response=StackResponse(operation='change', kind='either', clause=clause))
    selection = Effect(output=Endpoint(event='became-target', subject='deck', actor='you', fragment='t:creature'))
    validate_effects(base, [response], [clause])
    with pytest.raises(ValueError, match='responder selects the stack object'):
        validate_effects(base, [response, selection], [clause])
