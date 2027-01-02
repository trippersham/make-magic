"""A price chosen on the cast governs the payment event and its dependent result."""

import os
import subprocess
import sys
from dataclasses import replace

from pipeline.transforms.strategy.action_values import action_values
from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, OBJ, card, packet, ref, trigger
from pipeline.transforms.strategy.tests.test_cost_events import BASE
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, STATIC, effect
from pipeline.transforms.strategy.tests.test_wc_payment_ban import check
from pipeline.transforms.strategy.tests.test_wc_payment_occurrence import CAST, PLAYER, listener
from pipeline.transforms.strategy.typed_guards import AnnouncedValue


def offering(clause, expression, *, variable=False, mana='{X}{G}', rules=()):
    text = f'As an additional cost to cast this spell, {clause}.\nDraw a card.'
    effects = [effect(DRAW)]
    participants = []
    if variable:
        text += '\nDestroy X target nonland permanents.'
        expression = dict(expression, effect={'line': 3, 'targets': 'X'})
        count = {'kind': 'exact', 'amount': {'from': 'action', 'property': 'chosen_x'}}
        eligible = dict(OBJ, fragment='-t:land', zone='battlefield', controller='either')
        participants.append(named(targeting=True, eligible=eligible, count=count))
        effects.append(effect(event='permanent-destroyed', subject=ref('chosen'), line=3))
    fee = {'id': 'fee', 'line': 1, 'optional': False, 'cost': dict(BASE, additional=expression)}
    spell = dict(ACTION, kind='spell', participants=participants, line=2, additional=fee, effects=effects)
    graph = deck(
        (card('Offering', 'Instant', text, mana_cost=mana), packet(spell)),
        listener('lose life', 'life-loss-drain', subject='player'),
        *rules,
    )
    assert not graph.gaps and not graph.incomplete
    (price,) = graph.payment_components
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    return graph, price, draw


def use(graph, edge, choice=None, x: int | None = 0):
    total = CastPaymentTotal('first', edge.object_id, 'a', None)
    return action_values(graph, edge, identity='first', actor='a', chosen_x=x, choice=choice, payment=total)


def check_loss(graph, price, draw, payment, expected, *, result=None, dependent=None, bound_amount=None, **facts):
    (watch,) = graph.select(Selector(1, 'draw-a-card'))
    loss = Observation('life-loss-drain', PLAYER | CAST | facts, {}, producer_key=price.key, announcement=payment)
    move = Observation('draw-a-card', PLAYER | CAST, {}, announcement=result)
    valid, bound = graph.bind_pending(price, loss)
    outcome = graph.replace_pending(price, loss, [])
    effect = graph.replace_pending(draw, move, [], payments=[loss])
    assert valid is outcome.permitted is graph.matches_outcome(watch, outcome) is expected
    if expected:
        assert outcome.observed and outcome.observed.completed
        assert bound.facts['amount'] == outcome.observed.facts['amount'] == bound_amount
    else:
        assert outcome.observed is None
    assert effect.permitted is (expected if dependent is None else dependent)
    assert bool(effect.observed and effect.observed.completed) is (effect.permitted is True)


def check_named_payer():
    """An incomplete allocation cannot reconcile a known conflict over the casting seat."""
    life = {'event': 'life-loss-drain', 'subject': ref('you'), 'quantity': 2}
    fee = {'id': 'fee', 'line': 1, 'optional': True, 'cost': dict(BASE, events=[life])}
    text = (
        'As an additional cost to cast this spell, you may pay 2 life.\nIf you paid the additional cost, draw a card.'
    )
    result = effect(DRAW, payment='fee')
    spell = dict(ACTION, kind='spell', participants=[], line=2, additional=fee, effects=[result])
    optional = deck((card('Offering', 'Instant', text, mana_cost='{G}'), packet(spell)))
    alternative, _, _ = offering('pay 5 life or pay {2}', {'one_of': {'life': 5, 'mana': '{2}'}})
    receipt = CastPaymentTotal('first', '0', 'a', 1)
    for graph, amount in ((optional, 2), (alternative, 5)):
        assert not graph.gaps
        (price,) = graph.payment_components
        selected = None
        if graph is alternative:
            selected = action_values(
                graph, price, identity='first', actor='a', chosen_x=0, payment=receipt, choice='life'
            )
        for payer, expected in (('a', None), ('b', False), ('a', None)):
            loss = Observation(
                'life-loss-drain',
                dict(PLAYER | CAST, object=payer, amount=amount),
                {},
                producer_key=price.key,
                cast_payment=receipt,
                announcement=selected,
            )
            assessment = check(graph, 'G', origin='hand', receipt=receipt, extras=[loss])
            # X on the life payment alone cannot establish the spell's proposed mana value.
            assert assessment.route is (None if graph is alternative else True)
            assert assessment.paid is assessment.permitted is expected
            if selected:
                bound = check(graph, 'G', origin='hand', receipt=receipt, extras=[loss], announcement=selected)
                assert bound.route is True
                assert bound.paid is bound.permitted is (payer == 'a')
            assert graph.replace_pending(price, loss, []).permitted is (payer == 'a')


def check_alternative():
    expression = {'one_of': {'life': 5, 'mana': '{2}'}}
    clause = 'pay 5 life or pay {2}'
    graph, price, draw = offering(clause, expression)
    life, mana = (use(graph, price, arm) for arm in ('life', 'mana'))
    paid, other = (use(graph, draw, arm) for arm in ('life', 'mana'))
    foreign, fee, _ = offering(clause, expression)
    for selected, facts, expected in (
        (life, {'amount': 5}, True),
        (life, {'amount': 1}, False),
        (life, {'quantity': 6}, False),
        (life, {'amount': 5, 'quantity': 4}, False),
        (mana, {'amount': 5}, False),
        (None, {'amount': 5}, None),
        (AnnouncedValue(price.source_id, 'first', 5), {'amount': 5}, None),
        (use(foreign, fee, 'life'), {'amount': 5}, None),
        (life, {}, True),
    ):
        check_loss(graph, price, draw, selected, expected, bound_amount=5, **facts)

    # Result evidence can supply the choice to this price, never to an independent proposal.
    for result, quantity, allowed in ((paid, 5, True), (paid, 6, False), (other, 5, False), (paid, 5, True)):
        check_loss(graph, price, draw, None, None, result=result, dependent=allowed, quantity=quantity)
    for result, allowed in ((paid, True), (other, False), (paid, True)):
        check_loss(graph, price, draw, life, True, result=result, dependent=allowed, bound_amount=5)
    # The fixed mana cost alone supplies no evidence of a chosen alternative.
    fixed, fee, result = offering(clause, expression, mana='{G}')
    check_loss(fixed, fee, result, None, None, quantity=5)
    for arm in ('life', 'mana', 'life'):
        price_choice = use(fixed, fee, arm, x=None)
        result_choice = use(fixed, result, arm, x=None)
        for selected, decision in ((price_choice, None), (None, result_choice), (price_choice, result_choice)):
            check_loss(
                fixed,
                fee,
                result,
                selected,
                arm == 'life' if selected else None,
                result=decision,
                dependent=arm == 'life',
                bound_amount=5,
                quantity=5,
            )


def check_prohibition():
    line = "Players can't lose life."
    rule = {
        'kind': 'pending',
        'clause': line,
        'match': trigger('life-loss-drain', actor='either', subject='player')['match'],
        'disposition': {'kind': 'prohibit'},
    }
    ban_card = card('Rule', 'Enchantment', line), packet(dict(STATIC, effects=[effect(replace=rule)]))
    graph, _, draw = offering('pay 3 life or pay {1}', {'one_of': {'life': 3, 'mana': '{1}'}}, rules=[ban_card])
    (ban,) = graph.modifiers
    for arm, allowed in (('mana', True), ('life', False), (None, None), ('mana', True)):
        selected = use(graph, draw, arm) if arm else None
        move = Observation('draw-a-card', PLAYER | CAST, {}, announcement=selected)
        outcome = graph.replace_pending(draw, move, [ban])
        assert outcome.permitted is allowed, arm
        if allowed is False:
            assert outcome.status == 'prohibited'


def check_variable_life():
    graph, price, draw = offering('pay X life', {'life': 'X'}, variable=True)
    payment = use(graph, price, x=3)
    check_loss(graph, price, draw, payment, True, bound_amount=3)
    check_loss(graph, price, draw, payment, False, quantity=2)
    check_loss(graph, price, draw, use(graph, price, x=0), False, quantity=0)
    check_loss(graph, price, draw, use(graph, price, x=None), None, quantity=3)
    check_loss(graph, price, draw, None, None, result=use(graph, draw, x=3), dependent=False, quantity=4)
    for count, expected in [(3, True), (1, False), (3, True)]:
        check_loss(
            graph,
            price,
            draw,
            use(graph, price, x=None),
            None,
            result=use(graph, draw, x=3),
            dependent=expected,
            quantity=count,
        )
    check_loss(graph, price, draw, payment, True, bound_amount=3, quantity=3)


def check_variable_sacrifice():
    graph, price, draw = offering('sacrifice X creatures', {'sacrifice': 't:creature', 'count': 'X'}, variable=True)
    objects = {name: {'type_line': 'Creature'} for name in ('one', 'two')}
    facts = dict(CAST, actor='you', object='one', object_controller='you', second='two', second_controller='you')
    move = Observation('draw-a-card', PLAYER | CAST, objects)
    pair = Observation(
        'permanent-sacrificed', facts, objects, producer_key=price.key, announcement=use(graph, price, x=2)
    )
    for proposal, expected in (
        (pair, True),
        (replace(pair, facts=dict(facts, amount=1)), False),
        (replace(pair, facts=dict(facts, second='one')), False),
        (replace(pair, facts=dict(facts, second=None)), None),
        (replace(pair, announcement=use(graph, price, x=0)), False),
        (replace(pair, announcement=None), None),
        (pair, True),
    ):
        assert graph.bind_pending(price, proposal)[0] is expected
        assert graph.replace_pending(draw, move, [], payments=[proposal]).permitted is expected


def check_exile_count():
    """The target limit X is independent of the number exiled from hand."""
    text = (
        'As an additional cost to cast this spell, you may exile any number of white cards from your hand. '
        'This spell costs {2} less to cast for each card exiled this way.\nDraw a card for each target.\n'
        'Exile target creature with mana value X or less.'
    )
    expression = {
        'exile_from_hand': 'c:w',
        'count': 'N',
        'reduce_generic_each': 2,
        'effect': {'line': 3, 'max_mana_value': 'X'},
    }
    fee = {'id': 'fee', 'line': 1, 'optional': True, 'cost': dict(BASE, additional=expression)}
    slot = named(targeting=True, eligible=dict(OBJ, fragment='t:creature', zone='battlefield', controller='either'))
    exile = effect(event='card-exiled', subject=ref('chosen'), line=3, payment='fee')
    spell = dict(ACTION, kind='spell', participants=[slot], line=2, additional=fee, effects=[effect(DRAW), exile])
    graph = deck((card('Offering', 'Instant', text, mana_cost='{X}{W}'), packet(spell)))
    assert not graph.gaps and not graph.incomplete
    (price,) = graph.payment_components
    (result,) = (e for e in graph.select(Selector(0, 'card-exiled')) if not e.payment_component)
    objects = {
        name: {'type_line': 'Creature', 'colors': ['W'], 'cmc': 0} for name in ('held', 'other', 'third', 'target')
    }
    move = Observation('card-exiled', dict(CAST, actor='you', object='target', origin='battlefield'), objects)
    facts = dict(CAST, actor='you', object='held', origin='hand', object_owner='you')
    yes = action_values(graph, price, actor='a', identity='first', chosen_x=0, pay_optional=True)
    for selected, count, expected in (
        (yes, 1, True),
        (yes, 0, False),
        (yes, 3, None),
        (yes, None, None),
        (replace(yes, pay_optional=False), 1, False),
        (None, 1, None),
        (yes, 1, True),
    ):
        loss = Observation(
            'card-exiled', dict(facts, quantity=count), objects, producer_key=price.key, announcement=selected
        )
        assert graph.bind_pending(price, loss)[0] is expected, count
        assert graph.replace_pending(result, move, [], payments=[loss]).permitted is expected

    first, second, third = (Member(key, 'object', owner='you', zone='hand') for key in ('held', 'other', 'third'))
    for last, expected in (
        (third, True),
        (first, False),
        (replace(third, owner='opponent'), False),
        (replace(third, zone='graveyard'), False),
        (replace(third, token=True), False),
        (replace(third, identity=None), None),
        (third, True),
    ):
        group = ParticipantEvidence(price, {'object': (first, second, last)}, {}, 'you')
        loss = Observation(
            'card-exiled', dict(facts, amount=3), objects, producer_key=price.key, announcement=yes, participants=group
        )
        valid, bound = graph.bind_pending(price, loss)
        assert valid is expected, last
        assert graph.replace_pending(result, move, [], payments=[loss]).permitted is expected
        if expected:
            assert bound.facts['amount'] == 3
            projected = replace(loss, facts=dict(CAST, actor='you'))
            valid, adopted = graph.bind_pending(price, projected)
            assert valid is True and adopted.facts['amount'] == 3
            assert graph.replace_pending(result, move, [], payments=[projected]).permitted is True
            assert graph.bind_pending(price, replace(loss, facts=dict(facts, quantity=2)))[0] is False
            wrong = replace(loss, objects=objects | {'third': {'type_line': 'Creature', 'colors': ['G']}})
            assert graph.bind_pending(price, wrong)[0] is False
            alone = replace(loss, announcement=None)
            chosen = replace(move, announcement=replace(yes, edge=result))
            assert graph.replace_pending(result, chosen, [], payments=[alone]).permitted is True


def test_payment_choice():
    if CANONICAL:
        check_named_payer()
        check_alternative()
        check_variable_life()
        check_variable_sacrifice()
        check_prohibition()
        check_exile_count()
    else:
        env = dict(os.environ, MAKE_MAGIC_AUTHOR_CONTRACT='canonical', MAKE_MAGIC_GRAPH_BUILDER='direct')
        env['PYTHONPATH'] = os.pathsep.join(sys.path)
        result = subprocess.run([sys.executable, '-B', __file__], env=env, text=True, capture_output=True, timeout=60)
        assert result.returncode == 0, result.stderr


if __name__ == '__main__':
    assert CANONICAL
    test_payment_choice()
