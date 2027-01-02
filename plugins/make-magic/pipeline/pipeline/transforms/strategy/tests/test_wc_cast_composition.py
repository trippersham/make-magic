"""Carry cast choices across target selection, payment and a proposed result."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.action_values import action_values
from pipeline.transforms.strategy.casting_payments import assess, stack_exit
from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member
from pipeline.transforms.strategy.provision_prices import quote
from pipeline.transforms.strategy.tests import test_wc_terms as terms
from pipeline.transforms.strategy.tests import test_wc_waiver as waiver
from pipeline.transforms.strategy.tests.test_ability_compiler import BASE, DRAW, TRIGGER, archived_packet, card, trigger
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import cast

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical cast announcements')


def test_native_kicker_is_optional_and_costs_the_printed_amount():
    text = (
        'Kicker {2}{G} (You may pay an additional {2}{G} as you cast this spell.)\n'
        'When this creature enters, if it was kicked, draw two cards.'
    )
    face = card('Citanul Woodreaders', 'Creature — Human Druid', text, mana_cost='{2}{G}') | {'cmc': 3}
    keyword = dict(BASE, keyword={'name': 'kicker', 'clause': 'Kicker {2}{G}'})
    entry = dict(
        TRIGGER,
        line=2,
        triggers=[trigger('creature-enters-battlefield', subject='self')],
        conditions=['if it was kicked'],
        effects=[dict(DRAW, quantity=2)],
    )
    graph = deck((face, archived_packet(entry, keywords=[keyword])))
    assert not graph.gaps and not graph.incomplete
    (native,) = (e for e, port in graph.native if port.event == 'spell-cast')
    action = cast(subject='0', origin='hand', mana_value=3)
    facts = {'actor': 'you', 'object': '0', 'caster': 'a', 'cast_id': 'one'}

    def pay(units, count=None):
        choice = None
        if count is not None:
            choice = action_values(graph, native, identity='one', actor='a', chosen_x=None, kicker_count=count)
        event = Observation(
            'spell-cast',
            facts,
            {'0': face},
            announcement=choice,
            cast_payment=CastPaymentTotal('one', '0', 'a', len(units)),
        )
        return assess(graph, action, (), event, units, timing=True).permitted

    assert pay('CCG') is True
    assert pay('CCG', 0) is True
    assert pay('CCG', 1) is False
    assert pay('CCCCGG', 1) is True
    assert pay('CCCCGG', 0) is False
    assert pay('CCCCGG') is False


def test_native_price_cannot_bypass_declared_targets():
    graph = terms.storm()
    (native,) = (e for e, port in graph.native if e.object_id == '0' and port.event == 'spell-cast')
    with pytest.raises(ValueError):
        action_values(graph, native, actor='a', identity='one', chosen_x=2, kicker_count=1)


def test_only_the_conditional_difference_needs_the_election():
    graph, edge = terms.switched()
    group = {'chosen': (terms.BODY,)}
    assert graph.participants(edge, group, actor='a').possible is True
    assert graph.participants(edge, {'chosen': ()}, actor='a').possible is None
    use = action_values(graph, edge, actor='a', identity='one', chosen_x=None, kicker_count=1)
    facts = {'cast_id': 'one', 'actor': 'you', 'object': '0'}
    event = Observation('spell-cast', facts, {}, action=edge.source_id, announcement=use)
    for change in ({}, {'actor': 'opponent'}, {'object': '1'}, {'source': '1'}, {'caster': 'b'}):
        context = replace(event, facts=facts | change).context()
        assert graph.participants(edge, group, actor='a', context=context).possible is (not change)


def test_modal_result_cannot_reuse_another_announcement():
    graph, (draw, _) = terms.modal(True)
    use = action_values(
        graph, draw, identity='one', actor='a', chosen_x=1, modes=('draw', 'mill'), battlefield=waiver.POOL
    )
    targets = {'draw': (Member('b', 'player'),), 'mill': (Member('c', 'player'),)}
    proof = graph.participants(draw, targets, actor='a', context=use.context()).evidence
    assert proof and terms.allocation(use, proof, 'CCCU').permitted is True
    for current, expected in (
        (use, True),
        (None, None),
        (replace(use, identity='two'), False),
        (replace(use, modes=('draw',)), False),
    ):
        facts = {'actor': 'opponent', 'object': 'b', 'caster': 'a', 'cast_id': current.identity if current else 'one'}
        event = Observation('draw-a-card', facts, {}, participants=proof, announcement=current, action=draw.source_id)
        result = graph.replace_pending(draw, event, ())
        assert result.permitted is expected
        assert (result.observed is not None) is (expected is True)


def test_waiver_and_target_share_the_cast_snapshot():
    graph, (rule, price) = waiver.board('Fierce Guardianship')
    wrong = replace(price, card=dict(graph.cards[0], mana_cost='{0}'))
    assert quote(rule, wrong, graph=graph, pool=waiver.POOL).possible is False
    edge = next(e for e in graph.abilities if e.kind == 'spell')
    use = action_values(graph, edge, identity='first', actor='a', chosen_x=None, battlefield=waiver.POOL)
    group = {'selected': (Member('other', 'spell', position=0, controller='b', zone='stack'),)}
    proof = graph.participants(edge, group, actor='a', context=use.context(), stack_identity='first').evidence
    assert proof
    cast_spell = waiver.pay(graph, (rule, price)).spell
    proposed = replace(cast_spell, participants=proof, announcement=use)
    action = cast(subject='0', origin='hand', mana_value=3, permanent_spell=False)

    def allocate(event, via=price, pool=None):
        return assess(graph, action, (), event, (), via=(rule, via), timing=True, battlefield=pool)

    assert allocate(proposed).permitted is True
    assert allocate(proposed, pool=CandidatePool((), True)).permitted is False
    second = replace(
        cast_spell,
        participants=proof,
        facts=cast_spell.facts | {'cast_id': 'second'},
        cast_payment=CastPaymentTotal('second', '0', 'a', 0),
    )
    stale = allocate(second, replace(price, identity='second'), waiver.POOL)
    assert stale.permitted is False
    assert stack_exit(graph, stale, identity='second', spell='0', caster='a')[0] is not True
