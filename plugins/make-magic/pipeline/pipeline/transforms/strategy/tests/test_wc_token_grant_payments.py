"""A token's granted mana activation has its own price alongside its intrinsic abilities."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.tests.test_ability_compiler import MAKE, OBJ, SPIRIT, card, packet
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_grant_shapes import ACTIVATE, STATIC, grant
from pipeline.transforms.strategy.tests.test_wc_mana_quantity import mana
from pipeline.transforms.strategy.tests.test_wc_participant_contract import effect, spell

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical direct author')


def issuer(name, symbol):
    source = card(name, 'Creature', f'Tokens you control have "{{T}}: Add {{{symbol}}}."')
    issue = grant({'ability': 'produce'}, subject=dict(OBJ, zone='battlefield', token=True, controller='you'))
    use = dict(ACTIVATE, id='produce', occurrence=2, participants=[], effects=[mana(symbol, 1)])
    return source, packet(dict(STATIC, effects=[issue]), use)


def maker(rule):
    source = card(rule.title() + ' maker', 'Sorcery', f'Create a {rule.title()} token.')
    create = effect(MAKE, definition=None, rule=rule, quantity=1, subject=dict(OBJ, token=True, controller='you'))
    return source, packet(spell([], create))


def test_activation_price_is_scoped_to_both_grant_and_token():
    makers = maker('treasure'), maker('gold')
    graph = deck(*makers, issuer('Druid', 'G'), issuer('Smith', 'R'))
    assert not graph.gaps
    assert [p for p in graph.payment_components if not p.granted_by] == list(deck(*makers).payment_components)
    producers = [a for a in graph.abilities if a.production and a.granted_by]
    assert len(producers) == 4
    assert all(a.payment_id and a.action_id == a.payment_id for a in producers)
    assert len({a.payment_id for a in producers}) == 4
    assert len(graph.payment_components) == 7
    objects = {a.object_id: t.subject() for a in producers for t in graph.tokens if a.holder == t.maker}
    for producer in producers:
        (tap,) = (p for p in graph.payment_components if p.payment_id == producer.payment_id)
        assert tap.source_id == producer.source_id and tap.action_id == producer.action_id
        assert tap.output and tap.output.event == 'became-tapped' and tap.output.subject == 'self'
        ports = [port.event for edge, port in graph.supplies if edge.payment_id == producer.payment_id]
        assert sorted(ports) == ['ability-activated', 'became-tapped', 'mana-produced']
        assert tap.payment_component == 1 and tap.production is tap.quantity is None
        assert producer.quantity == 1 and producer.cost == tap.cost
        holder = producer.object_id
        facts = {
            'actor': 'you',
            'object': holder,
            'token': True,
            'origin': 'battlefield',
            'activation_id': 'use',
            'tapped': False,
        }
        price = Observation('became-tapped', facts, objects, producer_key=tap.key)
        output = Observation('mana-produced', dict(facts, amount=1), objects)

        def paid(proposal, action=producer, result=output):
            return graph.replace_pending(action, result, [], payments=[proposal]).permitted

        assert paid(price) is True
        sibling = next(other for other in objects if other != holder)
        for fields in (
            {'object': sibling},
            {'object': str(producer.position)},
            {'tapped': True},
            {'activation_id': 'other'},
            {'object_controller': 'opponent'},
            {'token': False},
        ):
            assert paid(replace(price, facts=facts | fields)) is False
        for key in (None, *(p.key for p in graph.payment_components if p is not tap)):
            assert paid(replace(price, producer_key=key)) is False
        partial = replace(graph, payments=tuple(p for p in graph.payments if p is not tap))
        assert partial.replace_pending(producer, output, []).permitted is None
        assert paid(price) is True


def test_new_creature_receives_grant_but_its_tap_needs_haste():
    source = card('Souls', 'Sorcery', 'Create two 1/1 colorless Spirit creature tokens.')
    create = effect(MAKE, subject=dict(OBJ, token=True, controller='you'))
    doc = packet(spell([], create), tokens=[{'definition': 'spirit', 'token': SPIRIT}])
    graph = deck((source, doc), issuer('Druid', 'G'))
    assert not graph.gaps
    (tap,) = graph.payment_components
    (token,) = graph.tokens
    (producer,) = (a for a in graph.abilities if a.production)
    assert token.maker == tap.holder == producer.holder
    facts = {'actor': 'you', 'object': tap.object_id, 'token': True, 'origin': 'battlefield', 'tapped': False}
    for entered, keywords, expected in [
        (True, [], False),
        (True, ['Haste'], True),
        (True, None, None),
        (None, [], None),
        (False, [], True),
    ]:
        objects = {tap.object_id: dict(token.subject(), keywords=keywords)}
        payment = Observation('became-tapped', dict(facts, entered_this_turn=entered), objects, producer_key=tap.key)
        output = Observation('mana-produced', facts, objects)
        assert graph.bind_pending(tap, payment)[0] is expected
        assert graph.replace_pending(producer, output, [], payments=[payment]).permitted is expected
        annotated = replace(output, facts=dict(facts, entered_this_turn=entered))
        assert graph.replace_pending(producer, annotated, []).permitted is expected
        assert (
            graph.replace_pending(producer, replace(annotated, facts=dict(facts, tapped=True)), []).permitted is False
        )
