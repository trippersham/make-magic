"""A recurring price identifies a component, not the particular cast that paid it."""

import os
import subprocess
import sys
from dataclasses import replace

import pytest

from pipeline.transforms.strategy.action_values import action_values
from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import BASE as HEADER
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, card, packet, ref, trigger
from pipeline.transforms.strategy.tests.test_cost_events import BASE
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_discard_price import DISCARD
from pipeline.transforms.strategy.tests.test_wc_offer_guards import offer
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect
from pipeline.transforms.strategy.tests.test_wc_payment_ban import check
from pipeline.transforms.strategy.tests.test_wc_payment_ban import offer as contribution
from pipeline.transforms.strategy.tests.test_wc_payment_contract import SAC, sacrifice
from pipeline.transforms.strategy.tests.test_wc_price_continuity import spells

PLAYER = {'object': 'you', 'actor': 'you'}
CAST = {'cast_id': 'first', 'caster': 'a'}
FIELD = {'object': 'field', 'actor': 'you', 'object_controller': 'you', 'origin': 'battlefield'}
OBJECTS = {'field': {'type_line': 'Land Creature'}}


def check_results() -> None:
    """One permanent qualifies for both spells. Neither can borrow another cast's price."""
    graph = spells()
    assert not graph.gaps
    land, creature = (component for component in graph.payment_components if component.casting)
    # Convoke contributes to the cast without a separate additional-cost declaration.
    tap = contribution(graph, 'helper', ['G'], position=1)
    (helper,) = (p for p in graph.payment_components if p.key == tap.producer_key)
    for spell, expected in ((creature.object_id, True), (land.object_id, False), (creature.object_id, True)):
        receipt = CastPaymentTotal('first', spell, 'a', 0)
        assert graph.bind_pending(helper, replace(tap, cast_payment=receipt))[0] is expected
    for component, event, spent in ((land, 'library-shuffled', 3), (creature, 'draw-a-card', 1)):
        (result,) = graph.select(Selector(component.position, event))
        move = Observation(event, PLAYER | CAST, OBJECTS)
        for change, expected in (
            ({}, True),
            ({'cast_id': 'other'}, False),
            ({'caster': 'b'}, False),
            ({'actor': 'opponent'}, False),
            ({'controller': 'opponent'}, False),
            ({'chosen_type': False}, component.position == 0),
            ({'chosen_type': None}, True if component.position == 0 else None),
            ({}, True),
        ):
            facts = dict(FIELD, **CAST, chosen_type=True) | change
            fee = Observation(SAC, facts, OBJECTS, producer_key=component.key)
            price = check(
                graph, *(['G'] * spent), spent=spent, origin='hand', subject=component.object_id, extras=[fee]
            )
            assert price.permitted is expected
            outcome = graph.replace_pending(result, move, [], payments=[fee])
            assert outcome.permitted is expected
            if expected:
                assert outcome.observed and outcome.observed.completed and outcome.observed.facts['object'] == 'you'
            else:
                assert outcome.observed is None and outcome.status == ('unknown' if expected is None else 'rejected')


def listener(action, event, **filters):
    watch = dict(
        ACTION,
        kind='triggered',
        participants=[],
        created_by=None,
        missing_trigger=None,
        triggers=[trigger(event, **filters)],
        effects=[effect(DRAW)],
    )
    return card('Observer', 'Enchantment', f'Whenever you {action}, draw a card.'), packet(watch)


def check_payment_listener() -> None:
    """Standalone prices, their listeners and the spell must agree on the same cast."""
    text = 'As an additional cost to cast this spell, sacrifice a land.\nDraw a card.'
    fee = {'id': 'fee', 'line': 1, 'optional': False, 'cost': dict(BASE, events=[sacrifice(fragment='t:land')])}
    spell = dict(ACTION, kind='spell', participants=[], line=2, additional=fee, effects=[effect(DRAW)])
    graph = deck(
        (card('Offering', 'Instant', text, mana_cost='{G}'), packet(spell)),
        listener('sacrifice a land', SAC, fragment='t:land'),
    )
    assert not graph.gaps
    (price,) = graph.payment_components
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    (watcher,) = graph.select(Selector(1, 'draw-a-card'))
    move = Observation('draw-a-card', PLAYER | CAST, OBJECTS)
    total = CastPaymentTotal('first', price.object_id, 'a', 1)
    for receipt, expected in (
        (total, True),
        (replace(total, spell='1'), False),
        (replace(total, caster='b'), False),
        (replace(total, cast_id='second'), False),
        (None, True),
        (total, True),
    ):
        paid = Observation(SAC, FIELD | CAST, OBJECTS, producer_key=price.key, cast_payment=receipt)
        outcome = graph.replace_pending(price, paid, [])
        assert graph.bind_pending(price, paid)[0] is expected
        assert outcome.permitted is expected
        assert bool(outcome.observed and outcome.observed.completed) is expected
        assert graph.matches_outcome(watcher, outcome) is expected
        assert graph.replace_pending(draw, move, [], payments=[paid]).permitted is expected
        assert check(graph, 'G', spent=1, origin='hand', extras=[paid]).permitted is expected


def check_contribution_listener() -> None:
    """The same one-card contribution is proposed directly and as a unit of a spell's price."""
    keyword = dict(HEADER, line=1, keyword={'name': 'delve', 'clause': 'Delve'})
    graph = deck(
        (card('Helper', 'Creature', 'Delve', mana_cost='{1}'), packet(keywords=[keyword])),
        listener('exile a card from your graveyard', 'card-exiled', origin='graveyard'),
    )
    assert not graph.gaps
    (price,) = graph.payment_components
    (watcher,) = graph.select(Selector(1, 'draw-a-card'))
    for delta, expected in (
        ({}, True),
        ({'amount': 1}, True),
        ({'amount': 2}, False),
        ({'quantity': 2}, False),
        ({'amount': 0}, False),
        ({'token': True}, False),
        ({'object_owner': 'opponent'}, False),
        ({'object_owner': None}, None),
        ({'origin_player': 'b'}, False),
        ({'destination': 'hand'}, False),
        ({}, True),
    ):
        fuel = contribution(graph, 'fuel')
        proposal = replace(fuel, facts=fuel.facts | delta)
        outcome = graph.replace_pending(price, proposal, [])
        assessment = check(graph, proposal, origin='hand')
        assert graph.bind_pending(price, proposal)[0] is expected, delta
        assert outcome.permitted is assessment.paid is assessment.permitted is expected, delta
        assert graph.matches_outcome(watcher, outcome) is expected
        if expected:
            assert outcome.observed and outcome.observed.completed and outcome.observed.facts['amount'] == 1
        else:
            assert outcome.observed is None


def withering_boon():
    text = 'As an additional cost to cast this spell, pay 3 life.\nCounter target creature spell.'
    source = card('Withering Boon', 'Instant', text, mana_cost='{1}{B}') | {'cmc': 2}
    eligible = {'kind': 'spell', 'controller': 'either', 'zone': 'stack', 'fragment': 't:creature', 'guards': []}
    target = named('target', targeting=True, eligible=eligible)
    counter = effect(event='spell-countered', subject=ref('target'), unrestricted=True)
    life = {'event': 'life-loss-drain', 'subject': ref('you'), 'quantity': 3}
    fee = {'id': 'fee', 'line': 1, 'optional': False, 'cost': dict(BASE, events=[life])}
    row = dict(ACTION, kind='spell', line=2, participants=[target], additional=fee, effects=[counter])
    return source, row


def check_payer_listener() -> None:
    """The payment is an input even when the listener is queried before the counter."""
    source, row = withering_boon()
    graph = deck((source, packet(row)), listener('lose life', 'life-loss-drain', subject='player'))
    assert not graph.gaps
    (price,) = graph.payment_components
    (counter,) = graph.select(Selector(0, 'spell-countered'))
    (watcher,) = graph.select(Selector(1, 'draw-a-card'))
    move = Observation(
        'spell-countered',
        dict(CAST, actor='you', object='target', origin='stack', object_controller='opponent'),
        {'target': {'type_line': 'Creature'}},
    )
    for change, expected in [
        ({'controller': 'you'}, True),
        ({'controller': 'opponent'}, False),
        ({'object': 'a'}, True),
        ({'object': 'b'}, False),
        ({'object': None}, None),
        ({'object': 'opponent'}, False),
        ({'quantity': 3}, True),
        ({'amount': None}, True),
        ({'amount': 0}, False),
        ({'quantity': 0}, False),
        ({'amount': 1, 'quantity': 3}, False),
        ({'amount': 3, 'quantity': 1}, False),
        ({'amount': False}, False),
        ({'object': 'a', 'controller': 'you'}, True),
    ]:
        proposal = Observation('life-loss-drain', PLAYER | CAST | change, {}, producer_key=price.key)
        valid, bound = graph.bind_pending(price, proposal)
        outcome = graph.replace_pending(price, proposal, [])
        assert valid is outcome.permitted is expected
        if valid:
            assert bound.facts['amount'] == 3
        assert graph.matches_outcome(watcher, outcome) is expected
        result = graph.replace_pending(counter, move, [], payments=[proposal])
        assert result.permitted is expected
        assert bool(result.observed and result.observed.completed) is (expected is True)
        assessment = check(graph, 'C', 'B', spent=2, origin='hand', extras=[proposal])
        assert assessment.route is True and assessment.paid is assessment.permitted is expected


def check_keyword_price() -> None:
    """A price from a shared definition must agree with the casting occurrence too."""
    for keyword, event, facts, kind in (
        ('Jump-start', 'discard', {'origin': 'hand', 'object_owner': 'you'}, 'Creature'),
        (
            'Replicate—Tap an untapped Horror you control.',
            'became-tapped',
            {'origin': 'battlefield', 'object_controller': 'you', 'tapped': False},
            'Creature — Horror',
        ),
        (
            'Improvise',
            'became-tapped',
            {'origin': 'battlefield', 'object_controller': 'you', 'tapped': False},
            'Artifact',
        ),
    ):
        term = keyword.split('—')[0].lower()
        citation = dict(HEADER, line=1, keyword={'name': term, 'clause': keyword})
        graph = deck((card('Example', 'Instant', keyword, mana_cost='{1}'), packet(keywords=[citation])))
        assert not graph.gaps
        (price,) = graph.payment_components
        (result,) = (a for a in graph.abilities if a.payment_id == price.payment_id and not a.payment_component)
        move = Observation(
            'spell-copied' if term == 'replicate' else 'spell-cast',
            dict(
                CAST,
                object=price.object_id,
                actor='you',
                origin='graveyard' if term == 'jump-start' else 'stack' if term == 'replicate' else 'hand',
            ),
            {price.object_id: graph._cards[0]},
        )
        total = CastPaymentTotal('first', price.object_id, 'a', 0)
        base = Observation(
            event,
            dict(facts, object='helper', actor='you', **CAST),
            {'helper': {'type_line': kind}},
            producer_key=price.key,
            cast_payment=total,
        )
        # A discard already implies a hand. Tapping requires evidence of battlefield origin.
        missing = 'object' if event == 'discard' else 'origin'
        other = replace(total, cast_id='second')
        for proposed, alone, together in (
            (base, True, True),
            (replace(base, cast_payment=other), False, False),
            (replace(base, facts=dict(base.facts, cast_id='second'), cast_payment=other), True, False),
            (replace(base, facts=base.facts | {missing: None}), None, None),
            (base, True, True),
        ):
            assert graph.bind_pending(price, proposed)[0] is alone, term
            assert graph.replace_pending(price, proposed, []).permitted is alone, term
            assert graph.replace_pending(result, move, [], payments=[proposed]).permitted is together, term


def check_receipts(route: str) -> None:
    graph = offer(route, 'a creature')
    assert not graph.gaps
    (price,) = graph.payment_components
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    move = Observation('draw-a-card', PLAYER, OBJECTS)
    fee = Observation(SAC, FIELD, OBJECTS, producer_key=price.key)

    def permits(result: Observation, *payments: Observation) -> bool | None:
        return graph.replace_pending(draw, result, [], payments=payments).permitted

    # Permission to propose a result makes no assertion about actual payment.
    assert permits(move) is True and permits(move, fee) is True
    named = replace(move, facts=PLAYER | CAST)
    crossed = replace(fee, facts=dict(FIELD, cast_id='other'))
    if route in ('activated', 'contingent'):
        assert permits(named, crossed) is True
        return
    assert permits(named, crossed) is False
    total = CastPaymentTotal('first', price.object_id, 'a', 1)
    pending = replace(move, cast_payment=total)
    paid = replace(fee, cast_payment=total)
    assert permits(pending, paid) is True
    assert permits(pending, crossed) is False
    assert permits(named, replace(fee, facts=dict(FIELD, caster=' '))) is False
    assert permits(pending, replace(paid, facts=dict(FIELD, cast_id='other'))) is False
    assert permits(replace(pending, facts=dict(PLAYER, caster='b')), fee) is False
    for bad in (
        replace(total, spell='you'),
        replace(total, cast_id='other'),
        replace(total, caster='b'),
        replace(total, mana_spent=0),
        replace(total, mana_spent=True),
    ):
        assert permits(pending, replace(fee, cast_payment=bad)) is False
        assert permits(replace(move, cast_payment=bad), paid) is False
    assert permits(named, paid) is True and permits(pending, fee) is True
    assert permits(pending, paid) is True


def check_fixed_choice() -> None:
    """A payment election with a fixed cost needs no invented X."""
    graph = offer('optional', 'a creature')
    assert not graph.gaps
    (price,) = graph.payment_components
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    for elected in (True, False, True):
        chosen = action_values(graph, price, identity='first', actor='a', chosen_x=None, pay_optional=elected)
        assert chosen.chosen_x is None and chosen.effective_x is None
        fee = Observation(SAC, FIELD | CAST, OBJECTS, producer_key=price.key, announcement=chosen)
        selected = action_values(graph, draw, identity='first', actor='a', chosen_x=None, pay_optional=elected)
        move = Observation('draw-a-card', PLAYER | CAST, OBJECTS, announcement=selected)
        assert graph.replace_pending(price, fee, []).permitted is elected
        assert graph.replace_pending(draw, move, [], payments=[fee]).permitted is elected
    with pytest.raises(ValueError, match='No printed X'):
        action_values(graph, price, identity='first', actor='a', chosen_x=0, pay_optional=True)
    with pytest.raises(ValueError):
        replace(chosen, pay_optional=1)


def check_compound_price() -> None:
    """Insolent Neonate must pay both costs on one activation."""
    source = card(
        'Insolent Neonate',
        'Creature — Vampire',
        'Menace\nDiscard a card, Sacrifice this creature: Draw a card.',
        mana_cost='{R}',
    )
    cost = dict(BASE, events=[DISCARD, {'event': SAC, 'subject': ref('self')}])
    row = dict(ACTION, kind='activated', line=2, participants=[], cost=cost, effects=[effect(DRAW)])
    menace = dict(HEADER, keyword={'name': 'menace', 'clause': 'Menace'})
    graph = deck((source, packet(row, keywords=[menace])))
    assert not graph.gaps and not graph.incomplete
    discard, body = graph.payment_components
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    objects = {'0': source, 'hand': card('Forest', 'Basic Land — Forest')}
    use = {'activation_id': 'first', 'actor': 'you'}
    move = Observation('draw-a-card', dict(use, object='you'), objects)
    paid = Observation(
        SAC, dict(use, object='0', origin='battlefield', object_controller='you'), objects, producer_key=body.key
    )
    facts = dict(use, origin='hand', object_owner='you', object='hand')
    fee = Observation('discard', facts, objects, producer_key=discard.key)
    original = graph.replace_pending(discard, fee, []).observed
    assert original and original.completed
    for change, alone, together in [
        ({}, True, True),
        ({'object': '0'}, False, False),
        ({'activation_id': 'other'}, True, False),
        ({'object': None}, None, None),
        ({}, True, True),
    ]:
        facts.update(object='hand', activation_id='first')
        facts.update(change)
        assert original.facts['object'] == 'hand' and original.facts['activation_id'] == 'first'
        assert graph.bind_pending(discard, fee)[0] is alone
        assert graph.bind_pending(body, paid)[0] is True
        for pair in ((paid, fee), (fee, paid)):
            result = graph.replace_pending(draw, move, [], payments=pair)
            assert result.permitted is together
            assert bool(result.observed and result.observed.completed) is (together is True)


def test_payment_occurrence() -> None:
    if CANONICAL:
        check_results()
        check_payment_listener()
        check_contribution_listener()
        check_payer_listener()
        check_keyword_price()
        for route in ('required', 'optional', 'activated', 'contingent'):
            check_receipts(route)
        check_fixed_choice()
        check_compound_price()
    else:
        env = dict(os.environ, MAKE_MAGIC_AUTHOR_CONTRACT='canonical', MAKE_MAGIC_GRAPH_BUILDER='direct')
        env['PYTHONPATH'] = os.pathsep.join(sys.path)
        result = subprocess.run([sys.executable, '-B', __file__], env=env, text=True, capture_output=True, timeout=60)
        assert result.returncode == 0, result.stderr


if __name__ == '__main__':
    assert CANONICAL
    test_payment_occurrence()
